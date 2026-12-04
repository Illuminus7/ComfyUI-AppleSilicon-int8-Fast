"""Patch: strided / non-contiguous FP8 tensor ops on MPS (the global fp8 copy fix).

MPS has no strided float8 copy kernel, so materializing a non-contiguous fp8 tensor
raises "Undefined type Float8_e4m3fn". Wrap the primitive rather than each call site.

Newer torch copies some fp8 dtypes natively (torch 2.15: e4m3fn yes, e5m2 no), so install()
probes each dtype and wraps only for the ones that still fail; with none failing it installs
nothing, and these hot tensor methods keep no Python wrapper.
"""

import sys

import torch

TAG = "[AppleSilicon-int8-Fast/fp8_strided]"

_installed = False
_FP8 = (torch.float8_e4m3fn, torch.float8_e5m2)
# materializing methods only: views never copy, so they don't crash
_METHODS = ("reshape", "contiguous", "clone")


def _probe_ops():
    """Strided copies through each wrapped method, on a transposed (non-contiguous) tensor."""
    return (lambda t: t.t().contiguous(), lambda t: t.t().reshape(-1),
            lambda t: t.t().clone(memory_format=torch.contiguous_format), lambda t: t[:, ::2].contiguous())


def _needs_fallback(dtype):
    """True when a strided copy of dtype fails (or comes out wrong) on MPS."""
    base = torch.arange(64 * 48, dtype=torch.uint8).reshape(64, 48).view(dtype)
    try:
        mps = base.to("mps")
        for fn in _probe_ops():
            if not torch.equal(fn(mps).cpu().view(torch.uint8), fn(base).view(torch.uint8)):
                return True
    except RuntimeError:
        return True
    return False


def _wrap(orig, dtypes=_FP8):
    from ._common import as_uint8_view

    def method(self, *args, **kwargs):
        if self.dtype in dtypes and self.device.type == "mps":
            try:
                return orig(self, *args, **kwargs)
            except RuntimeError as e:
                if "Float8" not in str(e):
                    raise  # a real error, not the MPS strided-fp8 limitation
                # Keep pure byte copies/re-striding on MPS via a zero-copy uint8 alias
                if isinstance(self, torch.Tensor):
                    try:
                        return orig(as_uint8_view(self), *args, **kwargs).view(self.dtype)
                    except Exception:
                        pass
                return orig(self.cpu(), *args, **kwargs).to("mps")
        return orig(self, *args, **kwargs)

    return method


def install():
    global _installed
    if _installed:
        return
    if sys.platform != "darwin":
        return
    if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        return
    _installed = True
    failing = tuple(d for d in _FP8 if _needs_fallback(d))
    if not failing:
        print(f"{TAG} torch copies strided FP8 natively on MPS; nothing to patch.")
        return
    for name in _METHODS:
        setattr(torch.Tensor, name, _wrap(getattr(torch.Tensor, name), failing))
    names = ", ".join(str(d).replace("torch.", "") for d in failing)
    print(f"{TAG} strided {names} ops ({', '.join(_METHODS)}) fall back to CPU on MPS (global fp8 copy fix).")
