"""Patch: accumulate a bypass-mode LoRA into the layer output in place on MPS.

ComfyUI's bypass forward computes base(x) + up(down(x)) * scale as a full-size up GEMM,
a scale pass and an add, i.e. three extra writes of the layer output. With MiniMax H3's
turbo LoRA at 16k tokens that is ~11% of every step. Here the up projection is one
addmm into the fresh base output (beta=1, alpha=scale). Plain linear LoRAs only;
conv/Tucker/DoRA adapters and custom g() keep the stock forward.
DEFAULT ON on MPS; ASFP8_LORA_BYPASS=off disables.
"""

import sys
import weakref

import torch

TAG = "[AppleSilicon-int8-Fast/lora_bypass]"

_installed = False
# Keyed by id(up) with weakref-driven eviction (never WeakKeyDictionary on torch.Tensor:
# weakref.ref(t1) == weakref.ref(t2) invokes Tensor.__eq__ and raises on multi-element tensors).
# Value: (weakref.ref(up), key, down cast or None, up^T cast or None). Only casts are stored,
# never up/down or a view of them: a view keeps its base alive, so up's weakref would never
# fire and every LoRA ever loaded would stay in GPU memory.
_cast_cache = {}


def _version(t):
    """t._version, or -1 for an inference tensor (made under torch.inference_mode, as the
    model streamer loads LoRAs), which has no version counter: reading it raises."""
    return -1 if t.is_inference() else t._version


def _evict(uid, ref):
    entry = _cast_cache.get(uid)
    if entry is not None and entry[0] is ref:
        _cast_cache.pop(uid, None)


def install():
    global _installed
    if _installed or sys.platform != "darwin":
        return
    from . import _caps
    if not _caps.resolve("ASFP8_LORA_BYPASS", default_on=True, cap=_caps.is_mps):
        return
    try:
        from comfy.weight_adapter.base import WeightAdapterBase
        from comfy.weight_adapter.bypass import BypassForwardHook
        from comfy.weight_adapter.lora import LoRAAdapter
    except Exception:
        return
    orig = BypassForwardHook._bypass_forward
    from . import _upstream
    if not _upstream.allow("comfy.weight_adapter.bypass:BypassForwardHook._bypass_forward", orig, TAG):
        return

    def _get_cached_pair(up, down, alpha, device, dtype):
        """(down, up_t, scale_base) on the target device/dtype. A LoRA whose file dtype differs
        from the compute dtype (e.g. fp16/fp32 LoRA on a bf16/int8 model) is cast once while
        its weights are resident on `device`, not on every diffusion step. Weights already in
        the compute dtype are used as they are and never cached (see _cast_cache)."""
        base_scale = (float(alpha) / down.shape[0]) if alpha is not None else 1.0
        cast_up = up.device != device or up.dtype != dtype
        cast_down = down.device != device or down.dtype != dtype
        if not (cast_up or cast_down):
            return down, up.t(), base_scale
        resident = up.device == device and down.device == device
        uid = id(up)
        key = (id(down), _version(up), _version(down), device, dtype)
        if resident:
            cached = _cast_cache.get(uid)
            if cached is not None and cached[0]() is up and cached[1] == key:
                return (down if cached[2] is None else cached[2],
                        up.t() if cached[3] is None else cached[3], base_scale)
        down_c = down.to(device=device, dtype=dtype) if cast_down else down
        up_t = up.to(device=device, dtype=dtype).t() if cast_up else up.t()
        if resident:
            ref = weakref.ref(up, lambda r, u=uid: _evict(u, r))
            _cast_cache[uid] = (ref, key, down_c if cast_down else None, up_t if cast_up else None)
        return down_c, up_t, base_scale

    def _bypass_forward(self, x, *args, **kwargs):
        a = self.adapter
        w = getattr(a, "weights", None)
        if not (type(a) is LoRAAdapter and x.device.type == "mps" and not getattr(a, "is_conv", False)
                and type(a).g is WeightAdapterBase.g and isinstance(w, (list, tuple)) and len(w) >= 4
                and w[3] is None and all(v is None for v in w[4:])):
            return orig(self, x, *args, **kwargs)
        up, down, alpha = w[0], w[1], w[2]
        out = self.original_forward(x, *args, **kwargs)
        if out.dtype != x.dtype or not out.is_contiguous() or out.shape[-1] != up.shape[0]:
            return out + a.h(x, out)
        down_c, up_t, base_scale = _get_cached_pair(up, down, alpha, x.device, x.dtype)
        scale = base_scale * float(getattr(a, "multiplier", 1.0))
        hidden = torch.nn.functional.linear(x, down_c).reshape(-1, down_c.shape[0])
        out.view(-1, out.shape[-1]).addmm_(hidden, up_t, alpha=scale)
        return out

    BypassForwardHook._bypass_forward = _bypass_forward
    _installed = True
    print(f"{TAG} bypass-mode LoRA accumulated in place on MPS (cached dtype + one addmm per layer).")
