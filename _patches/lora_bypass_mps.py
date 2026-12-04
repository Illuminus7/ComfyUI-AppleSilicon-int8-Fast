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
# Value: (weakref.ref(up), key, down_c, up_t, base_scale)
_cast_cache = {}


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
        """Cache (down, up_t, scale_base) on the target device/dtype when weights are already
        resident on `device`, so a LoRA whose file dtype differs from compute dtype (e.g.
        fp16/fp32 LoRA on a bf16/int8 model) isn't re-cast on every diffusion step."""
        uid = id(up)
        key = (id(down), up._version, down._version, device, dtype)
        if up.device == device and down.device == device:
            cached = _cast_cache.get(uid)
            if cached is not None and cached[0]() is up and cached[1] == key:
                return cached[2], cached[3], cached[4]
        down_c = down if (down.device == device and down.dtype == dtype) else down.to(device=device, dtype=dtype)
        up_t = (up if (up.device == device and up.dtype == dtype) else up.to(device=device, dtype=dtype)).t()
        base_scale = (float(alpha) / down.shape[0]) if alpha is not None else 1.0
        if up.device == device and down.device == device:
            ref = weakref.ref(up, lambda r, u=uid: _evict(u, r))
            _cast_cache[uid] = (ref, key, down_c, up_t, base_scale)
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
