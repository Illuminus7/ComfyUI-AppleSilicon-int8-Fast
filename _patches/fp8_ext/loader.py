"""JIT loader for the fp8-native matmul2d MPS extension (patches #3 and #20).

Builds fp8_matmul2d.mm through torch.utils.cpp_extension.load; guarded and cached, and
returns None on any failure so the caller falls back to the decode path.

Space-in-path workaround: cpp_extension emits torch's lib `-L` UNQUOTED, so a space in
torch's install path breaks the link. Point the linker at a no-space symlink to torch/lib
and build under a no-space directory; both are reverted on failure.
"""

import os
import shutil

import torch

from .._extbuild import (  # noqa: F401  (re-exported for the build-lock tests)
    _abandoned_lock_cleanup,
    _build_timeout,
    _clear_stale_lock,
    _cpp_load_guarded,
    default_nospace_root,
    find_ninja,
    ninja_on_path,
    nospace_torch_lib,
    versioned_build_dir,
)

_mod = None
_tried = False

_NOSPACE_ROOT = default_nospace_root()


def _nospace_torch_lib():
    """Return a no-space path to torch/lib (via symlink if the real path has a space)."""
    return nospace_torch_lib(_NOSPACE_ROOT)


def module():
    global _mod, _tried
    if _tried:
        return _mod
    _tried = True

    # build when EITHER seam wants it; the callers separately decide whether to USE it
    from .. import _caps
    if not (_caps.resolve("ASFP8_FP8_EXT", default_on=True, cap=_caps.kernel_gate) or
            _caps.resolve("ASFP8_FP8_NATIVE", default_on=True, cap=_caps.kernel_gate)):
        return None
    if shutil.which("xcrun") is None:
        print("[fp8_ext] no Metal toolchain (xcrun); fp8-native disabled.")
        return None

    # cpp_extension runs the ninja *binary* from PATH, and ComfyUI-Desktop often
    # launches without homebrew/venv bins on it: _prepare adds it for the build only
    ninja_dir = find_ninja("[fp8_ext]", "fp8-native", which=shutil.which)
    if ninja_dir is None:
        return None

    try:
        import torch.utils.cpp_extension as cpp
        from torch.utils.cpp_extension import load as cpp_load
    except Exception as e:
        print(f"[fp8_ext] cpp_extension unavailable: {e!r}")
        return None

    here = os.path.dirname(os.path.abspath(__file__))
    src = os.path.join(here, "fp8_matmul2d.mm")
    # per torch version, Python ABI, and source digest: never reload a stale or ABI-mismatched .so
    build_dir = versioned_build_dir(_NOSPACE_ROOT, "ext", torch.__version__, src)
    os.makedirs(build_dir, exist_ok=True)
    _clear_stale_lock(build_dir, "[fp8_ext]")

    print("[fp8_ext] compiling the FP8 Metal kernel (first use; seconds to a few "
          "minutes depending on the toolchain) — not frozen, this resumes when the "
          "build ends.", flush=True)

    def _prepare():
        saved = cpp.TORCH_LIB_PATH
        cpp.TORCH_LIB_PATH = _nospace_torch_lib()
        path_undo = ninja_on_path(ninja_dir)

        def undo():
            cpp.TORCH_LIB_PATH = saved
            path_undo()
        return undo

    try:
        _mod = _cpp_load_guarded(
            cpp_load,
            prepare=_prepare,
            name="asfp8_fp8_matmul2d",
            sources=[src],
            extra_cflags=["-ObjC++"],  # no -std: torch sets its own
            extra_ldflags=["-framework", "Metal", "-framework", "Foundation"],
            build_directory=build_dir,
            verbose=False,
        )
    except Exception as e:
        print(f"[fp8_ext] build failed; fp8-native disabled: {e!r}")
        _mod = None
    return _mod


def available():
    return module() is not None
