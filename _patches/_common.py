"""Shared helpers: FP8 decode, and rebinding helpers that other modules import by name.

torch 2.15 casts float8_e4m3fn natively on MPS; older torch (and e5m2 everywhere) has no
MPS FP8 casts, so FP8 decodes via a 256-entry uint8 LUT built on CPU (where the cast
works) and gathered on-device, which is bit-exact with a real FP8->float cast.
"""

import sys

import torch

FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)

_lut_cache = {}
_native = {}


def native_fp8(dtype):
    """Does MPS cast `dtype` <-> float32 natively, bit-exact with the CPU cast? Probed once.
    Call before tensor_to_fp8 patches Tensor.to, which would make the probe test the LUT."""
    ok = _native.get(dtype)
    if ok is None:
        bits = torch.arange(256, dtype=torch.uint8).view(dtype)
        x = torch.randn(4096, generator=torch.Generator().manual_seed(0)) * 300
        try:
            ok = (torch.allclose(bits.to("mps").to(torch.float32).cpu(), bits.to(torch.float32), rtol=0, atol=0, equal_nan=True)
                  and torch.equal(x.to("mps").to(dtype).cpu().view(torch.uint8), x.to(dtype).view(torch.uint8)))
        except (RuntimeError, TypeError):  # torch without the MPS cast raises one or the other, by version
            ok = False
        _native[dtype] = ok
    return ok


def fp8_to_float_lut(dtype, device, out_dtype=torch.float32):
    """Return a cached 256-entry LUT (`out_dtype`) for FP8 `dtype`, on `device`."""
    key = (dtype, out_dtype, device.type, getattr(device, "index", None))
    lut = _lut_cache.get(key)
    if lut is None:
        lut = torch.arange(256, dtype=torch.uint8).view(dtype).to(out_dtype).to(device)
        _lut_cache[key] = lut
    return lut


def as_uint8_view(t):
    """Zero-copy uint8 view of any 1-byte-element tensor (contiguous or strided) on its own device."""
    if t.is_contiguous():
        return t.view(torch.uint8)
    out = torch.empty(0, dtype=torch.uint8, device=t.device)
    out.set_(t.untyped_storage(), t.storage_offset(), t.shape, t.stride())
    return out


def decode_fp8(t, out_dtype=torch.float32):
    """Decode an FP8 tensor to `out_dtype` on its own device (MPS-safe)."""
    device = t.device
    if device.type == "mps" and native_fp8(t.dtype):
        return t.to(out_dtype)
    lut = fp8_to_float_lut(t.dtype, device, out_dtype)
    if t.is_contiguous():
        idx = t.view(torch.uint8).to(torch.long)
    else:
        # View raw bytes as uint8 on-device so .contiguous() stays on MPS without CPU bounce
        try:
            idx = as_uint8_view(t).contiguous().to(torch.long)
        except Exception:
            idx = t.cpu().contiguous().view(torch.uint8).to(torch.long).to(device)
    return lut[idx]


_rebinds = []
_first_load = []


def on_first_model_load(fn):
    """Run fn once more at the first model load, when every custom node (sorted after this
    one) has been imported."""
    if not _first_load:
        import comfy.model_management as mm
        orig = mm.load_models_gpu

        done = False

        def load_models_gpu(*args, **kwargs):
            nonlocal done
            if not done:
                done = True
                # restore only if nothing wrapped us since: else putting orig back would
                # drop that wrapper, and we stay in its chain as a pass-through
                if mm.load_models_gpu is load_models_gpu:
                    mm.load_models_gpu = orig
                for f in _first_load:
                    f()
            return orig(*args, **kwargs)

        mm.load_models_gpu = load_models_gpu
    _first_load.append(fn)


# this package's own module name: "_patches" under pytest, but ComfyUI imports the node from its
# path ("/…/custom_nodes/ComfyUI-AppleSilicon-int8-Fast._patches"), so a literal never matches
_PKG = __name__.rpartition(".")[0]


def training(*tensors):
    """True while ComfyUI trains a model, or autograd records one of tensors. The shaders have no
    backward pass: their output is cut off from the graph (or, in place, changed behind its back),
    so a replaced function that training can reach has to run the stock one then."""
    mm = sys.modules.get("comfy.model_management")
    if mm is not None and getattr(mm, "in_training", False):
        return True
    return torch.is_grad_enabled() and any(isinstance(t, torch.Tensor) and t.requires_grad for t in tensors)


def _sweep(pairs=None):
    target_pairs = _rebinds if pairs is None else pairs
    for mod in list(sys.modules.values()):
        mname = getattr(mod, "__name__", None)
        if isinstance(mname, str) and (mname == _PKG or mname.startswith(_PKG + ".")):
            continue
        try:
            items = list(vars(mod).items())
        except TypeError:
            continue
        for name, val in items:
            if name.startswith("_orig"):
                continue
            for old, new in target_pairs:
                if val is old:
                    setattr(mod, name, new)


def rebind_everywhere(old, new):
    """Point every module-level reference to `old` at `new`: model code and custom nodes
    bind helpers by name at import, and custom nodes sorted after this one import later,
    so sweep now and once more at the first model load."""
    if not _rebinds:
        on_first_model_load(_sweep)
    _rebinds.append((old, new))
    _sweep([(old, new)])


def unrebind_everywhere(old, new):
    """Undo a previous `rebind_everywhere(old, new)` without leaving stale entries."""
    _rebinds[:] = [(o, n) for o, n in _rebinds if not (o is old and n is new)]
    _sweep([(new, old)])
