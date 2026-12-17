"""JIT loader for the packed-int4 matmul2d MPS extension.

Opt-in via ASFP8_INT4_EXT=1; guarded and cached, and returns None on any failure. Same
space-in-path workaround as fp8_ext.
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
from .. import _env

_mod = None
_tried = False

_NOSPACE_ROOT = default_nospace_root()


def _nospace_torch_lib():
    return nospace_torch_lib(_NOSPACE_ROOT)


def module():
    global _mod, _tried
    if _tried:
        return _mod
    _tried = True

    if _env.get("ASFP8_INT4_EXT") != "1":
        return None
    if shutil.which("xcrun") is None:
        print("[int4_ext] no Metal toolchain (xcrun); int4-native disabled.")
        return None

    ninja_dir = find_ninja("[int4_ext]", "int4-native", which=shutil.which)
    if ninja_dir is None:
        return None

    try:
        import torch.utils.cpp_extension as cpp
        from torch.utils.cpp_extension import load as cpp_load
    except Exception as e:
        print(f"[int4_ext] cpp_extension unavailable: {e!r}")
        return None

    here = os.path.dirname(os.path.abspath(__file__))
    src = os.path.join(here, "int4_matmul2d.mm")
    # per torch version, Python ABI, and source digest: never reload a stale or ABI-mismatched .so
    build_dir = versioned_build_dir(_NOSPACE_ROOT, "int4_ext", torch.__version__, src)
    os.makedirs(build_dir, exist_ok=True)
    _clear_stale_lock(build_dir, "[int4_ext]")

    print("[int4_ext] compiling the INT4 Metal kernel (first use; seconds to a few "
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
            name="asfp8_int4_matmul2d",
            sources=[src],
            extra_cflags=["-ObjC++"],  # no -std: torch sets its own
            extra_ldflags=["-framework", "Metal", "-framework", "Foundation"],
            build_directory=build_dir,
            verbose=False,
        )
    except Exception as e:
        print(f"[int4_ext] build failed; int4-native disabled: {e!r}")
        _mod = None
    return _mod


def available():
    return module() is not None
