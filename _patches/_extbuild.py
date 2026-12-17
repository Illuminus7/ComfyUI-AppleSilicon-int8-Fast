"""Shared guards for the JIT Metal-extension builds (fp8_ext / int4_ext).

torch's cpp_extension.load takes no timeout and guards each build directory with a
FileBaton whose wait() spins on os.path.exists forever, so a lock left by a killed
process stalls every later build.
"""

import atexit
import hashlib
import os
import shutil
import sys
import threading
import time
from . import _env

# seconds for one cold build (ASFP8_EXT_BUILD_TIMEOUT; <=0 disables the watchdog)
BUILD_TIMEOUT_DEFAULT = 600.0


def default_nospace_root():
    """Per-user build cache under /tmp (avoids spaces in ComfyUI/venv paths and multi-user clashes)."""
    try:
        return f"/tmp/asfp8_build_{os.getuid()}"
    except AttributeError:
        return "/tmp/asfp8_build"


def nospace_torch_lib(root):
    """Return a no-space path to torch/lib (via an atomic per-target symlink if needed)."""
    import torch.utils.cpp_extension as cpp
    real = cpp.TORCH_LIB_PATH
    if " " not in real:
        return real
    os.makedirs(root, exist_ok=True)
    h = hashlib.sha256(real.encode("utf-8")).hexdigest()[:8]
    link = os.path.join(root, f"torchlib_{h}")
    if os.path.islink(link):
        try:
            if os.readlink(link) == real:
                return link
        except OSError:
            pass
    tmp_link = f"{link}.{os.getpid()}.{threading.get_ident()}"
    try:
        if os.path.lexists(tmp_link):
            os.unlink(tmp_link)
        os.symlink(real, tmp_link)
        os.replace(tmp_link, link)
    except OSError:
        try:
            if os.path.lexists(tmp_link):
                os.unlink(tmp_link)
        except OSError:
            pass
        return real
    return link


def find_ninja(tag, disabled_label, which=None):
    """Where torch's builder can run the `ninja` binary from, without changing PATH.

    "" when ninja is already on PATH; the pip `ninja` package's folder when only that has it
    (ComfyUI-Desktop often starts without homebrew or venv folders on PATH); None when
    neither does, and the build stays off.
    """
    if which is None:
        which = shutil.which
    if which("ninja") is not None:
        return ""
    try:
        import ninja  # ships a bundled `ninja` executable
        bin_dir = getattr(ninja, "BIN_DIR", None) or os.path.join(
            os.path.dirname(ninja.__file__), "data", "bin"
        )
    except Exception as e:
        print(f"{tag} ninja not importable ({e!r}); {disabled_label} disabled.")
        return None
    if os.path.isdir(bin_dir) and which("ninja", path=bin_dir) is not None:
        return bin_dir
    print(f"{tag} ninja binary not found on PATH; {disabled_label} disabled "
          "(pip install ninja into the ComfyUI venv).")
    return None


def ninja_on_path(ninja_dir):
    """For one build: put ninja_dir first on PATH (torch runs `ninja` from PATH) and return
    the undo. Nothing changes when ninja is already on PATH."""
    if not ninja_dir:
        return lambda: None
    return _env.prepend_path_temporarily(ninja_dir)


def versioned_build_dir(root, prefix, torch_version, src_path):
    """Build directory isolated by torch version, Python ABI, and source digest."""
    py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    try:
        with open(src_path, "rb") as f:
            src_hash = hashlib.sha256(f.read()).hexdigest()[:8]
    except OSError:
        src_hash = "unknown"
    safe_tv = str(torch_version).replace(" ", "_").replace("/", "_")
    return os.path.join(root, f"{prefix}-torch{safe_tv}-{py_tag}-{src_hash}")


def _build_timeout():
    try:
        return float(_env.get("ASFP8_EXT_BUILD_TIMEOUT", BUILD_TIMEOUT_DEFAULT))
    except ValueError:
        return BUILD_TIMEOUT_DEFAULT


# serialises prepare/load/undo: prepare() mutates torch's module-level TORCH_LIB_PATH,
# so two overlapping workers would each restore the other's temporary value
_BUILD_LOCK = threading.Lock()


def _lock_path(build_dir):
    return os.path.join(build_dir or "", "lock")


def _clear_stale_lock(build_dir, tag=""):
    """Drop a build lock that no live build could still own.

    Age-gated: the build root is shared, so a young lock may belong to another ComfyUI
    process, and removing it would put two ninja runs in one directory.
    """
    lock = _lock_path(build_dir)
    try:
        age = time.time() - os.path.getmtime(lock)
    except OSError:
        return
    # twice the abandon timeout: we stop waiting at T but never kill the build, so a
    # lock just past T may still belong to a compile that is slow rather than wedged
    timeout = _build_timeout()
    threshold = 2 * (timeout if timeout > 0 else BUILD_TIMEOUT_DEFAULT)
    if age <= threshold:
        return
    try:
        os.unlink(lock)
        print(f"{tag} cleared a stale build lock ({age:.0f}s old); a previous build "
              f"was killed before it could release it.", flush=True)
    except OSError:
        pass


def _abandoned_lock_cleanup(build_dir, thread, owned=True):
    """Cleanup for a build we stopped waiting on, since an abandoned daemon thread
    never reaches torch's baton-releasing `finally`.

    `owned` is false when our thread is merely blocked in FileBaton.wait(): it is alive
    but holds nothing, and unlinking there would free another process's lock.
    """
    lock = _lock_path(build_dir)

    def cleanup():
        if owned and thread.is_alive() and os.path.exists(lock):
            try:
                os.unlink(lock)
            except OSError:
                pass

    return cleanup


def _cpp_load_guarded(cpp_load, prepare=None, **kwargs):
    """`torch.utils.cpp_extension.load` with a wall-clock ceiling.

    torch's loader cannot be cancelled, so on expiry we raise and leave the build on a
    daemon thread. `prepare` runs on that thread and returns an undo callable: doing it
    around this call would restore the globals while an abandoned build still links.
    """
    timeout = _build_timeout()
    if timeout <= 0:
        with _BUILD_LOCK:
            undo = prepare() if prepare is not None else None
            try:
                return cpp_load(**kwargs)
            finally:
                if undo is not None:
                    undo()

    build_dir = kwargs.get("build_directory")
    # a lock already present isn't ours to clean up: we will be waiting on it
    pre_existing_lock = os.path.exists(_lock_path(build_dir))
    result = {}

    def run():
        undo = None
        with _BUILD_LOCK:
            try:
                if prepare is not None:
                    undo = prepare()
                result["mod"] = cpp_load(**kwargs)
            except BaseException as e:  # re-raised on the calling thread
                result["err"] = e
            finally:
                if undo is not None:
                    try:
                        undo()
                    except Exception:
                        pass

    label = os.path.basename(build_dir or "") or "ext"
    t = threading.Thread(target=run, name=f"asfp8-{label}-build", daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        atexit.register(
            _abandoned_lock_cleanup(build_dir, t, owned=not pre_existing_lock)
        )
        raise TimeoutError(
            f"Metal extension build still running after {timeout:g}s; giving up. "
            f"If this repeats, delete {build_dir} and restart. Raise "
            f"ASFP8_EXT_BUILD_TIMEOUT to allow a slower toolchain."
        )
    if "err" in result:
        raise result["err"]
    return result.get("mod")
