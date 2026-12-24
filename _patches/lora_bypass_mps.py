"""Patch: accumulate a bypass-mode LoRA into the layer output in place on MPS.

ComfyUI's bypass forward computes base(x) + up(down(x)) * scale as a full-size up GEMM,
a scale pass and an add, i.e. three extra writes of the layer output. With MiniMax H3's
turbo LoRA at 16k tokens that is ~11% of every step. Here the up projection is one
addmm into the fresh base output (beta=1, alpha=scale).

A LoKr's delta is kron(w1, w2) with a small w1 (often 4x4). ComfyUI applies w2 first and then w1
across the groups of the large output, through two transposes and a matmul with an inner size of 4:
over 80% of a bypass LoKr's time. Here a shader applies w1 to the input's groups instead (the same
product in the other order), and w2 is one addmm into the base output.

Plain linear LoRAs and LoKrs only; conv/Tucker/DoRA adapters and custom g() keep the stock forward.
DEFAULT ON on MPS; ASFP8_LORA_BYPASS=off disables.
"""

import sys
import weakref

import torch

TAG = "[AppleSilicon-int8-Fast/lora_bypass]"

_installed = False
# Keyed by id(up) with weakref-driven eviction (never WeakKeyDictionary on torch.Tensor:
# weakref.ref(t1) == weakref.ref(t2) invokes Tensor.__eq__ and raises on multi-element tensors).
# Value: (weakref.ref(up), key, down cast or None, up^T cast or None), or for a LoKr's w2 (or either
# of its factors) (weakref.ref(w2), key, cast). Only casts are stored,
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


def _cached_cast(t, device, dtype):
    """t on device in dtype; the cast is kept while t is alive and resident there."""
    if t.device == device and t.dtype == dtype:
        return t
    if t.device != device:
        return t.to(device=device, dtype=dtype)
    uid = id(t)
    key = (_version(t), device, dtype)
    cached = _cast_cache.get(uid)
    if cached is not None and cached[0]() is t and cached[1] == key:
        return cached[2]
    c = t.to(dtype=dtype)
    _cast_cache[uid] = (weakref.ref(t, lambda r, u=uid: _evict(u, r)), key, c)
    return c


_MAX_W1 = 16     # largest w1 side the shader takes; measured faster than stock up to there
_SUFFIX = {torch.bfloat16: "bf16", torch.float16: "f16", torch.float32: "f32"}
_mix_lib = None

_MIX_MSL = """
#include <metal_stdlib>
using namespace metal;

// x [R, m, n] -> out [R, l, n]: out[r, a] = sum_b w1[a, b] * x[r, b], four values of n per thread
template <typename T>
inline void lokr_mix(const device vec<T, 4>* x, const device float* w1, device vec<T, 4>* out,
                     uint l, uint m, uint n4, uint2 t) {
  float4 v[16];
  const device vec<T, 4>* xr = x + ulong(t.y) * m * n4 + t.x;
  for (uint b = 0; b < m; ++b) v[b] = float4(xr[b * n4]);
  device vec<T, 4>* o = out + ulong(t.y) * l * n4 + t.x;
  for (uint a = 0; a < l; ++a) {
    float4 s = 0.0f;
    for (uint b = 0; b < m; ++b) s += w1[a * m + b] * v[b];
    o[a * n4] = vec<T, 4>(s);
  }
}

#define LOKR_MIX(S, T) \
kernel void lokr_mix_##S(const device vec<T, 4>* x [[buffer(0)]], const device float* w1 [[buffer(1)]], \
                         device vec<T, 4>* out [[buffer(2)]], constant uint& l [[buffer(3)]], \
                         constant uint& m [[buffer(4)]], constant uint& n4 [[buffer(5)]], \
                         uint2 t [[thread_position_in_grid]]) { \
  lokr_mix<T>(x, w1, out, l, m, n4, t); \
}
LOKR_MIX(bf16, bfloat)
LOKR_MIX(f16, half)
LOKR_MIX(f32, float)
"""


def _mix(x, w1):
    """x [..., m*n] with w1 [l, m] applied across its m groups -> [R*l, n], fp32 math rounded once."""
    l, m = w1.shape
    n = x.shape[-1] // m
    x2 = x.reshape(-1, m * n).contiguous()
    if x2.storage_offset() % 4:
        x2 = x2.clone()
    R = x2.shape[0]
    out = torch.empty(R * l, n, device=x2.device, dtype=x2.dtype)
    getattr(_mix_lib, f"lokr_mix_{_SUFFIX[x2.dtype]}")(
        x2, w1.to(device=x2.device, dtype=torch.float32).contiguous(), out, l, m, n // 4, threads=(n // 4, R))
    return out


def _verify_mix():
    global _mix_lib
    _mix_lib = torch.mps.compile_shader(_MIX_MSL)
    g = torch.Generator().manual_seed(0)
    for l, m, n in ((4, 4, 12), (2, 3, 8), (16, 16, 4)):
        x, w1 = torch.randn(5, m * n, generator=g), torch.randn(l, m, generator=g)
        ref = torch.einsum("ab,rbn->ran", w1, x.view(5, m, n)).reshape(5 * l, n)
        for dtype, tol in ((torch.float32, 1e-5), (torch.float16, 2e-3), (torch.bfloat16, 1e-2)):
            got = _mix(x.to("mps", dtype), w1.to("mps")).cpu().float()
            if not ((got - ref).norm() / ref.norm()).item() < tol:
                return False
    return True


def _mix_ready():
    from . import _caps
    return _caps.kernel_ready("lokr_mix", _verify_mix)


def _lokr_parts(a, x, out):
    """(w1 fp32, w2 or None, (w2_a, w2_b) or None, scale) when LoKr adapter a can take the fast path for
    x -> out, else None. The scale is LoKrAdapter.h's."""
    w = getattr(a, "weights", None)
    if not (isinstance(w, (list, tuple)) and len(w) == 9 and w[7] is None and w[8] is None):
        return None
    w1, w2, alpha, w1_a, w1_b, w2_a, w2_b = w[:7]
    if (w1 is None and (w1_a is None or w1_b is None)) or (w2 is None and (w2_a is None or w2_b is None)):
        return None
    if any(t is not None and t.dim() != 2 for t in (w1, w2, w1_a, w1_b, w2_a, w2_b)):
        return None
    l, m = w1.shape if w1 is not None else (w1_a.shape[0], w1_b.shape[1])
    k, n = w2.shape if w2 is not None else (w2_a.shape[0], w2_b.shape[1])
    # w2 runs once per row of w1 here and once per column in stock, so a tall w1 would cost more
    if not (0 < m <= _MAX_W1 and 0 < l <= min(_MAX_W1, 2 * m) and n and n % 4 == 0
            and x.shape[-1] == m * n and out.shape[-1] == l * k and x.numel()):
        return None
    if w1 is None:
        rank = w1_b.shape[0]
        w1 = w1_a.to(x.device, torch.float32) @ w1_b.to(x.device, torch.float32)
    else:
        rank = w2_b.shape[0] if w2 is None else None
    scale = 1.0 if (rank is None or alpha is None) else float(alpha) / rank
    return w1, w2, None if w2 is not None else (w2_a, w2_b), scale


def _add_lokr(a, x, out):
    """out += scale * x @ kron(w1, w2)^T in place; False (out untouched) when a needs the stock h()."""
    if x.dtype not in _SUFFIX or x.requires_grad:
        return False
    parts = _lokr_parts(a, x, out)
    if parts is None or not _mix_ready():
        return False
    w1, w2, factors, scale = parts
    try:
        hidden = _mix(x, w1)
        if factors is not None:
            hidden = torch.nn.functional.linear(hidden, _cached_cast(factors[1], x.device, x.dtype))
            w2 = factors[0]
        w2 = _cached_cast(w2, x.device, x.dtype)
    except Exception as e:
        from . import _caps
        _caps.mark_kernel_failed("lokr_mix")
        print(f"{TAG} LoKr shader failed; using ComfyUI's own LoKr path from here on: {e!r}")
        return False
    out.view(-1, w2.shape[0]).addmm_(hidden, w2.t(), alpha=scale * float(getattr(a, "multiplier", 1.0)))
    return True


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
        from comfy.weight_adapter.lokr import LoKrAdapter
        from comfy.weight_adapter.lora import LoRAAdapter
    except Exception:
        return
    orig = BypassForwardHook._bypass_forward
    from . import _upstream
    if not _upstream.allow("comfy.weight_adapter.bypass:BypassForwardHook._bypass_forward", orig, TAG):
        return
    lokr_ok = _upstream.allow("comfy.weight_adapter.lokr:LoKrAdapter.h", LoKrAdapter.h, TAG)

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
        if (lokr_ok and type(a) is LoKrAdapter and x.device.type == "mps" and not getattr(a, "is_conv", False)
                and LoKrAdapter.g is WeightAdapterBase.g and LoKrAdapter.bypass_forward is WeightAdapterBase.bypass_forward):
            out = self.original_forward(x, *args, **kwargs)
            if out.dtype == x.dtype and out.is_contiguous() and _add_lokr(a, x, out):
                return out
            return out + a.h(x, out)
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
    print(f"{TAG} bypass-mode LoRA accumulated in place on MPS (cached dtype + one addmm per layer; LoKr w1 applied to the input).")
