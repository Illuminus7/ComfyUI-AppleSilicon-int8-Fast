"""Fix: comfy_kitchen FP8 quantization on MPS (e.g. Ideogram 4).

The eager backend dequantizes with plain fp8 casts, which MPS rejects before torch 2.15
(and still for e5m2); replace them with decode_fp8, which uses the native cast where it
exists and the LUT otherwise. NVFP4 dequant runs as one compile_shader pass (fp4 unpack, swizzled
fp8 block scale, tensor scale); MXFP8 and the to_blocked swizzle go through the CPU.
The registry resolves implementations by getattr() at call time, so overwriting the
module attributes is picked up by every dispatch.
"""

import sys

import torch

from . import _caps
from ._common import FP8_DTYPES, as_uint8_view, decode_fp8, native_fp8

TAG = "[AppleSilicon-int8-Fast/comfy_kitchen]"

_installed = False


def _cpu_dequant_on_mps(orig):
    """Run a comfy_kitchen eager dequant on CPU when its inputs are on MPS, then move
    the float result back. The block-scales are tiny, so the round-trip is cheap."""
    def wrapped(*args, **kwargs):
        dev = None
        for a in (*args, *kwargs.values()):
            if isinstance(a, torch.Tensor):
                dev = a.device
                break
        if dev is None or dev.type != "mps":
            return orig(*args, **kwargs)
        cargs = [a.cpu() if isinstance(a, torch.Tensor) else a for a in args]
        ckwargs = {k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in kwargs.items()}
        return orig(*cargs, **ckwargs).to(dev)

    return wrapped


_NVFP4_MSL = r"""
#include <metal_stdlib>
using namespace metal;

constant float E2M1[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                           -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

inline float e4m3(uchar u) {
  if ((u & 0x7Fu) == 0x7Fu) return NAN;
  const uint e = (u >> 3) & 15, m = u & 7;
  const float v = e ? ldexp(1.0f + float(m) / 8.0f, int(e) - 7) : ldexp(float(m) / 8.0f, -6);
  return (u & 128) ? -v : v;
}

// One thread per 16-element NVFP4 block (8 packed bytes -> 16 outputs): reads the swizzled
// 128x4 block scale once per block (8x fewer scale loads and index divs) and writes 4x vec4.
// Rounding matches comfy_kitchen: scale = T(T(tensor_scale) * T(block_scale)), out = T(fp4 * scale).
template <typename T>
inline void dequant(const device uchar* q, const device float* ts, const device uchar* bs, device T* out,
                    uint n_blk_row, uint n_cb, uint hi_first, uint bi) {
  const uint r = bi / n_blk_row, blk = bi % n_blk_row;
  const uint rb = r >> 7, rr = r & 127u, cb = blk >> 2;
  const uchar sb = bs[(ulong(rb) * n_cb + cb) * 512ul + (rr & 31u) * 16u + (rr >> 5) * 4u + (blk & 3u)];
  const float sf = float(T(float(T(ts[0])) * float(T(e4m3(sb)))));
  const device uchar4* qp = (const device uchar4*)(q + ulong(bi) * 8ul);
  const uchar4 b0 = qp[0], b1 = qp[1];
  device vec<T, 4>* op = (device vec<T, 4>*)(out + ulong(bi) * 16ul);
  #define UNPACK2(B, O) { \
    const uchar f0 = hi_first ? ((B).x >> 4) : ((B).x & 15u), s0 = hi_first ? ((B).x & 15u) : ((B).x >> 4); \
    const uchar f1 = hi_first ? ((B).y >> 4) : ((B).y & 15u), s1 = hi_first ? ((B).y & 15u) : ((B).y >> 4); \
    const uchar f2 = hi_first ? ((B).z >> 4) : ((B).z & 15u), s2 = hi_first ? ((B).z & 15u) : ((B).z >> 4); \
    const uchar f3 = hi_first ? ((B).w >> 4) : ((B).w & 15u), s3 = hi_first ? ((B).w & 15u) : ((B).w >> 4); \
    op[O]     = vec<T, 4>(T(E2M1[f0] * sf), T(E2M1[s0] * sf), T(E2M1[f1] * sf), T(E2M1[s1] * sf)); \
    op[(O)+1] = vec<T, 4>(T(E2M1[f2] * sf), T(E2M1[s2] * sf), T(E2M1[f3] * sf), T(E2M1[s3] * sf)); \
  }
  UNPACK2(b0, 0)
  UNPACK2(b1, 2)
  #undef UNPACK2
}

#define DQ(NAME, T) \
kernel void NAME(const device uchar* q [[buffer(0)]], const device float* ts [[buffer(1)]], const device uchar* bs [[buffer(2)]], \
                 device T* out [[buffer(3)]], constant uint& n_blk_row [[buffer(4)]], constant uint& n_cb [[buffer(5)]], \
                 constant uint& hi_first [[buffer(6)]], uint bi [[thread_position_in_grid]]) { \
  dequant<T>(q, ts, bs, out, n_blk_row, n_cb, hi_first, bi); \
}
DQ(nvfp4_bf16, bfloat)
DQ(nvfp4_f16, half)
DQ(nvfp4_f32, float)
"""

_nvfp4_lib = None
_NVFP4_SUFFIX = {torch.bfloat16: "bf16", torch.float16: "f16", torch.float32: "f32"}


def _nvfp4_mps(qx, per_tensor_scale, block_scales, output_type, hi_first):
    R, C = qx.shape[0], qx.shape[1] * 2
    out = torch.empty(R, C, device=qx.device, dtype=output_type)
    n_blk_row = C // 16
    n_cb = (n_blk_row + 3) // 4
    getattr(_nvfp4_lib, "nvfp4_" + _NVFP4_SUFFIX[output_type])(
        qx.contiguous(), per_tensor_scale.to(device=qx.device, dtype=torch.float32).reshape(1),
        as_uint8_view(block_scales).contiguous(), out,
        n_blk_row, n_cb, int(hi_first), threads=(R * n_blk_row, 1, 1))
    return out


def _nvfp4_verify(orig):
    def verify():
        global _nvfp4_lib
        try:
            _nvfp4_lib = torch.mps.compile_shader(_NVFP4_MSL)
        except Exception as e:
            print(f"{TAG} NVFP4 dequant shader did not compile; using the CPU path: {e!r}")
            return False
        from comfy_kitchen.float_utils import to_blocked
        g = torch.Generator().manual_seed(0)
        R, C = 200, 96   # ragged against the 128-row and 4-block tiles
        qx = torch.randint(0, 256, (R, C // 2), generator=g, dtype=torch.uint8)
        bs = to_blocked((torch.rand(R, C // 16, generator=g) * 4 + 0.1).to(torch.float8_e4m3fn), flatten=False)
        ts = torch.tensor(0.37)
        for dt in (torch.bfloat16, torch.float16):
            ref = orig(qx, ts, bs, dt)
            got = _nvfp4_mps(qx.to("mps"), ts.to("mps"), bs.to("mps"), dt, True).cpu()
            if not torch.equal(got, ref):
                print(f"{TAG} NVFP4 dequant self-check mismatch; using the CPU path.")
                return False
        return True
    return verify


def _nvfp4_dequant(orig, cpu_path):
    """dequantize_nvfp4 on MPS through the shader; anything else keeps the CPU round-trip."""
    def dequantize_nvfp4(qx, per_tensor_scale, block_scales, output_type=torch.bfloat16, hi_first=True):
        from . import _caps
        if (qx.device.type == "mps" and qx.dim() == 2 and qx.dtype == torch.uint8 and qx.numel() > 0
                and qx.shape[1] % 8 == 0 and output_type in _NVFP4_SUFFIX
                and per_tensor_scale.numel() == 1 and block_scales.element_size() == 1
                and block_scales.device.type == "mps"
                and _caps.kernel_ready("nvfp4_dequant", _nvfp4_verify(orig))):
            return _nvfp4_mps(qx, per_tensor_scale, block_scales, output_type, hi_first)
        return cpu_path(qx, per_tensor_scale, block_scales, output_type, hi_first)
    return dequantize_nvfp4


def install():
    global _installed
    if _installed:
        return
    if sys.platform != "darwin":
        return
    if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        return
    try:
        import comfy_kitchen  # noqa: F401  (ensures backends register)
        from comfy_kitchen.registry import registry
        import comfy_kitchen.backends.eager.quantization as qmod
    except Exception:
        return  # comfy_kitchen not installed; nothing to patch

    # separate from the gate above so a build without it still gets the fp8 fix
    try:
        import comfy_kitchen.float_utils as fumod
    except ImportError:
        fumod = None

    eager = registry._backends.get("eager")
    if eager is None:
        return

    orig_dequant = eager.dequantize_per_tensor_fp8
    orig_quant = eager.quantize_per_tensor_fp8

    def dequantize_per_tensor_fp8(x, scale, output_type=torch.bfloat16):
        if x.device.type == "mps" and x.dtype in FP8_DTYPES:
            s = scale.to(device=x.device, dtype=output_type) if isinstance(scale, torch.Tensor) else scale
            return decode_fp8(x, output_type) * s
        return orig_dequant(x, scale, output_type)

    def quantize_per_tensor_fp8(x, scale, output_type=torch.float8_e4m3fn):
        if x.device.type == "mps" and output_type in FP8_DTYPES:
            lp_max = (
                qmod.F8_E4M3_MAX if output_type == torch.float8_e4m3fn else qmod.F8_E5M2_MAX
            )
            inv_scale = (1.0 / scale).to(device=x.device, dtype=x.dtype) if isinstance(scale, torch.Tensor) else (1.0 / scale)
            temp = torch.clamp(x * inv_scale, -lp_max, lp_max)
            if native_fp8(output_type):
                return temp.to(output_type)
            return temp.to("cpu").to(output_type).to(x.device)  # no MPS cast for this FP8 dtype
        return orig_quant(x, scale, output_type)

    for mod in (eager, qmod):
        mod.dequantize_per_tensor_fp8 = dequantize_per_tensor_fp8
        mod.quantize_per_tensor_fp8 = quantize_per_tensor_fp8

    # getattr-guarded: a no-op on comfy_kitchen builds predating these formats
    nvfp4_mxfp8 = []
    for fname in ("dequantize_nvfp4", "dequantize_mxfp8"):
        orig_fn = getattr(eager, fname, None)
        if orig_fn is None:
            continue
        wrapped = _cpu_dequant_on_mps(orig_fn)
        if fname == "dequantize_nvfp4" and _caps.has_compile_shader():
            wrapped = _nvfp4_dequant(orig_fn, wrapped)
        for mod in (eager, qmod):
            setattr(mod, fname, wrapped)
        nvfp4_mxfp8.append(fname)

    # to_blocked pads via a strided fp8 copy MPS has no kernel for. View the bytes as uint8
    # so the padding + swizzle runs natively on MPS with zero CPU round-trip.
    orig_to_blocked = getattr(fumod, "to_blocked", None) if fumod is not None else None
    if orig_to_blocked is not None:
        def to_blocked(input_matrix, *args, **kwargs):
            if input_matrix.device.type == "mps" and input_matrix.dtype in FP8_DTYPES:
                try:
                    return orig_to_blocked(as_uint8_view(input_matrix), *args, **kwargs).view(input_matrix.dtype)
                except Exception:
                    return orig_to_blocked(input_matrix.cpu(), *args, **kwargs).to(input_matrix.device)
            return orig_to_blocked(input_matrix, *args, **kwargs)

        for mod in (fumod, qmod, comfy_kitchen):
            if getattr(mod, "to_blocked", None) is not None:
                mod.to_blocked = to_blocked
        nvfp4_mxfp8.append("to_blocked")

    _installed = True
    extra = f" (+ {', '.join(nvfp4_mxfp8)}; NVFP4 dequant in a shader, the rest via CPU)" if nvfp4_mxfp8 else ""
    print(f"{TAG} patched comfy_kitchen eager FP8 dequantize/quantize for MPS{extra}.")
