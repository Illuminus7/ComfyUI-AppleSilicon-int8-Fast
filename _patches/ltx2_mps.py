"""Patch: single-pass shaders for LTX-2.x's elementwise work on MPS.

Transformer: LTX normalizes q and k across all heads (RMSNorm over the full inner dim),
then rotates each head with a per-token bf16 table; on MPS that is the fused norm kernel
plus comfy_kitchen's eager RoPE, ~7% of a 1280x720 step. One shader reads each q/k row
once, normalizes, rotates in fp32 and writes it back, and q/k/v of one input share one
int8 activation quantize.

Diffusion VAE decoder (2.4/2.5): q/k/v are projected into one buffer and a shader does the
per-head RMSNorm + 3-axis RoPE in place from the small per-axis cos/sin tables (the eager
path builds a per-token rotation table and copies q/k/v out first), na3d reads the
buffer as strided views; the AdaLN pre-norms go through the fused norm kernel and SwiGLU's
silu(gate) * up is one pass.

Masks, STG, training, LoRA-patched norm weights and other layouts/dtypes run the original
forwards. DEFAULT ON where compile_shader works; ASFP8_LTX2_FUSED=off disables.
"""

import sys

import torch

from .int8_linear_kernel_mps import (
    ROWQ_MSL,
    _int8_linear_from_q,
    direct_int8_target,
    fused_failed,
    fused_ok,
    quant_target,
    shared_activation,
)

TAG = "[AppleSilicon-int8-Fast/ltx2]"

_installed = False
_lib = None
_orig = {}

_MSL = r"""
#include <metal_stdlib>
using namespace metal;
""" + ROWQ_MSL + r"""

constant constexpr uint TG = 128;

// x[row, C] in place: rmsnorm over C (weight w), then per head of 2 * half dims
// y_lo = f00 * lo + f01 * hi, y_hi = f10 * lo + f11 * hi with the token's [H, half, 2, 2]
// table f. A thread owns 4 consecutive pairs (quads) at a time. P = {C, half, N, table batch rows}
template <typename T>
inline void rms_rope_row(device T* x, const device T* w, const device T* f, constant long* P, float eps,
                         uint row, uint tid, uint sg, uint lane, threadgroup float* part) {
  const uint C = P[0], half_ = P[1], N = P[2], quads = C / 8;
  x += ulong(row) * C;
  f += (ulong(row / N) * P[3] + row % N) * C * 2;
  float4 lo[8], hi[8];
  float ss = 0.0f;
  for (uint j = 0; j < 8; ++j) {
    const uint q = tid + j * TG;
    if (q >= quads) break;
    const uint p = q * 4, e = p / half_ * 2 * half_ + p % half_;
    lo[j] = float4(*(device vec<T, 4>*)(x + e));
    hi[j] = float4(*(device vec<T, 4>*)(x + e + half_));
    ss += dot(lo[j], lo[j]) + dot(hi[j], hi[j]);
  }
  ss = simd_sum(ss);
  if (lane == 0) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = rsqrt((part[0] + part[1] + part[2] + part[3]) / float(C) + eps);
  for (uint j = 0; j < 8; ++j) {
    const uint q = tid + j * TG;
    if (q >= quads) break;
    const uint p = q * 4, e = p / half_ * 2 * half_ + p % half_;
    const float4 a = lo[j] * inv * float4(*(const device vec<T, 4>*)(w + e));
    const float4 b = hi[j] * inv * float4(*(const device vec<T, 4>*)(w + e + half_));
    const device vec<T, 4>* fr = (const device vec<T, 4>*)(f + p * 4);
    float4 ylo, yhi;
    for (uint c = 0; c < 4; ++c) {
      const float4 m = float4(fr[c]);
      ylo[c] = m.x * a[c] + m.y * b[c];
      yhi[c] = m.z * a[c] + m.w * b[c];
    }
    *(device vec<T, 4>*)(x + e) = vec<T, 4>(ylo);
    *(device vec<T, 4>*)(x + e + half_) = vec<T, 4>(yhi);
  }
}

// VAE decoder: q and k heads of 64 inside qkv[row, 3 * NH * 64], one simdgroup each with lane
// j holding interleaved pair j: rmsnorm over the head (weight qw / kw), then rotate the pair
// by its axis' angle (j < pt: frame, < pt + ph: row, else column) from the per-axis tables
// cs / sn = [T * pt | H * ph | W * pw]. P = {T, H, W, NH, pt, ph, pw, row stride}
template <typename T>
inline void na_rms_rope(device T* qkv, const device T* qw, const device T* kw, const device float* cs,
                        const device float* sn, constant long* P, float eps, uint gid, uint lane) {
  const uint Tn = P[0], Hn = P[1], Wn = P[2], NH = P[3], pt = P[4], ph = P[5];
  const uint s = gid / 32, which = s % 2, head = s / 2 % NH, row = s / 2 / NH;
  const uint wi = row % Wn, hi = row / Wn % Hn, ti = row / (Wn * Hn) % Tn;
  device vec<T, 2>* x = (device vec<T, 2>*)(qkv + ulong(row) * P[7] + (which * NH + head) * 64) + lane;
  const device vec<T, 2>* w = (const device vec<T, 2>*)(which ? kw : qw) + lane;
  float2 v = float2(*x);
  v *= rsqrt(simd_sum(dot(v, v)) / 64.0f + eps) * float2(*w);
  const uint t = lane < pt ? ti * pt + lane
               : lane < pt + ph ? Tn * pt + hi * ph + lane - pt
               : Tn * pt + Hn * ph + wi * P[6] + lane - pt - ph;
  const float c = cs[t], sv = sn[t];
  *x = vec<T, 2>(float2(c * v.x - sv * v.y, sv * v.x + c * v.y));
}

// g = silu(g) * u, in place
template <typename T>
inline void silu_mul(device T* g, const device T* u, uint i) {
  const float4 a = float4(((device vec<T, 4>*)g)[i]);
  ((device vec<T, 4>*)g)[i] = vec<T, 4>(a / (1.0f + exp(-a)) * float4(((const device vec<T, 4>*)u)[i]));
}

// out[b, t, h, d] *= 2 * sigmoid(gate[b, t, h]), in place
template <typename T>
inline void gate_heads_mul(device T* out, const device T* gate, uint dh4, uint i) {
  const uint head_idx = i / dh4;
  const float g = 2.0f / (1.0f + exp(-float(gate[head_idx])));
  ((device vec<T, 4>*)out)[i] = vec<T, 4>(float4(((device vec<T, 4>*)out)[i]) * g);
}

// Single-pass register-buffered gate_heads_mul + rotate + int8 quantize into to_out[0].
// Caller guarantees dh % 8 == 0 so every 8-element lane chunk sits within one head.
template <typename T, bool ROT, bool WRITE_OUT, int NSG, int MAXG>
inline void gate_heads_mul_q_impl(const device T* x, const device T* gate, device T* out,
                                  device char* q, device float* qs, uint D, uint H, uint dh,
                                  uint row, uint sg, uint lane, threadgroup float* red) {
  x += ulong(row) * D;
  gate += ulong(row) * H;
  q += ulong(row) * D;
  if (WRITE_OUT) out += ulong(row) * D;
  float buf[MAXG][8];
  float amax = 0.0f;
  const uint ng = D >> 8;
  int cnt = 0;
  for (uint gi = sg; gi < ng; gi += NSG) {
    const uint off = (gi << 8) + lane * 8;
    const float g = 2.0f / (1.0f + exp(-float(gate[off / dh])));
    const device vec<T, 4>* xv = (const device vec<T, 4>*)(x + off);
    const vec<T, 4> a_t = vec<T, 4>(float4(xv[0]) * g);
    const vec<T, 4> b_t = vec<T, 4>(float4(xv[1]) * g);
    if (WRITE_OUT) {
      device vec<T, 4>* ov = (device vec<T, 4>*)(out + off);
      ov[0] = a_t; ov[1] = b_t;
    }
    const float4 a = float4(a_t), b = float4(b_t);
    buf[cnt][0]=a.x; buf[cnt][1]=a.y; buf[cnt][2]=a.z; buf[cnt][3]=a.w;
    buf[cnt][4]=b.x; buf[cnt][5]=b.y; buf[cnt][6]=b.z; buf[cnt][7]=b.w;
    if (ROT) hadamard256_unscaled(buf[cnt]);
    #pragma clang loop unroll(full)
    for (short j = 0; j < 8; ++j) amax = max(amax, fabs(buf[cnt][j]));
    ++cnt;
  }
  rowq_buf_write<ROT, NSG, MAXG>(buf, q, qs + row, D, amax, sg, lane, red);
}

// Single-pass register-buffered RMSNorm(x, eps) * (1 + scale) + shift -> out + int8 (q, qs)
// for LTX2 BasicAVTransformerBlock (per-token or per-batch scale/shift).
template <typename T, bool ROT, int NSG, int MAXG>
inline void rms_adaln_q_impl(const device T* x, const device T* scale, const device T* shift,
                             device T* out, device char* q, device float* qs,
                             uint D, uint rpgS, uint rpgH, float eps, uint row,
                             uint sg, uint lane, threadgroup float* red_ss, threadgroup float* red_am) {
  x += ulong(row) * D;
  out += ulong(row) * D;
  q += ulong(row) * D;
  const uint ng = D >> 8;
  float buf[MAXG][8];
  float ss = 0.0f;
  int cnt = 0;
  for (uint gi = sg; gi < ng; gi += NSG) {
    const uint off = (gi << 8) + lane * 8;
    const device vec<T, 4>* xv = (const device vec<T, 4>*)(x + off);
    const float4 a = float4(xv[0]), b = float4(xv[1]);
    buf[cnt][0]=a.x; buf[cnt][1]=a.y; buf[cnt][2]=a.z; buf[cnt][3]=a.w;
    buf[cnt][4]=b.x; buf[cnt][5]=b.y; buf[cnt][6]=b.z; buf[cnt][7]=b.w;
    ss += dot(a, a) + dot(b, b);
    ++cnt;
  }
  ss = simd_sum(ss);
  if (lane == 0) red_ss[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  ss = simd_sum((lane < NSG) ? red_ss[lane] : 0.0f);
  const float inv = rsqrt(ss / float(D) + eps);
  const ulong sbase = ulong(row / rpgS) * D;
  const ulong hbase = ulong(row / rpgH) * D;
  float amax = 0.0f;
  cnt = 0;
  for (uint gi = sg; gi < ng; gi += NSG) {
    const uint off = (gi << 8) + lane * 8;
    const device vec<T, 4>* sv = (const device vec<T, 4>*)(scale + sbase + off);
    const device vec<T, 4>* hv = (const device vec<T, 4>*)(shift + hbase + off);
    float4 a = float4(buf[cnt][0], buf[cnt][1], buf[cnt][2], buf[cnt][3]) * inv * (1.0f + float4(sv[0])) + float4(hv[0]);
    float4 b = float4(buf[cnt][4], buf[cnt][5], buf[cnt][6], buf[cnt][7]) * inv * (1.0f + float4(sv[1])) + float4(hv[1]);
    const vec<T, 4> a_t = vec<T, 4>(a), b_t = vec<T, 4>(b);
    device vec<T, 4>* ov = (device vec<T, 4>*)(out + off);
    ov[0] = a_t; ov[1] = b_t;
    a = float4(a_t); b = float4(b_t);
    buf[cnt][0]=a.x; buf[cnt][1]=a.y; buf[cnt][2]=a.z; buf[cnt][3]=a.w;
    buf[cnt][4]=b.x; buf[cnt][5]=b.y; buf[cnt][6]=b.z; buf[cnt][7]=b.w;
    if (ROT) hadamard256_unscaled(buf[cnt]);
    #pragma clang loop unroll(full)
    for (short j = 0; j < 8; ++j) amax = max(amax, fabs(buf[cnt][j]));
    ++cnt;
  }
  rowq_buf_write<ROT, NSG, MAXG>(buf, q, qs + row, D, amax, sg, lane, red_am);
}

#define LTX_GQ_ONE(S, T, RS, ROT, OS, WOUT, NSG, MAXG) \
kernel void gate_heads_mul_q_##NSG##_##S##_##RS##_##OS(const device T* x [[buffer(0)]], const device T* gate [[buffer(1)]], \
                                                       device T* out [[buffer(2)]], device char* q [[buffer(3)]], \
                                                       device float* qs [[buffer(4)]], constant uint& D [[buffer(5)]], \
                                                       constant uint& H [[buffer(6)]], constant uint& dh [[buffer(7)]], \
                                                       uint row [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
                                                       uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup float red[NSG]; \
  gate_heads_mul_q_impl<T, ROT, WOUT, NSG, MAXG>(x, gate, out, q, qs, D, H, dh, row, sg, lane, red); \
}
#define LTX_GQ_PAIR(S, T, RS, ROT) \
LTX_GQ_ONE(S, T, RS, ROT, n, false, 8, 4) \
LTX_GQ_ONE(S, T, RS, ROT, o, true,  8, 4) \
LTX_GQ_ONE(S, T, RS, ROT, n, false, 16, 4) \
LTX_GQ_ONE(S, T, RS, ROT, o, true,  16, 4)

#define LTX_AQ_ONE(S, T, RS, ROT, NSG, MAXG) \
kernel void rms_adaln_q_##NSG##_##S##_##RS(const device T* x [[buffer(0)]], const device T* scale [[buffer(1)]], \
                                           const device T* shift [[buffer(2)]], device T* out [[buffer(3)]], \
                                           device char* q [[buffer(4)]], device float* qs [[buffer(5)]], \
                                           constant uint& D [[buffer(6)]], constant uint& rpgS [[buffer(7)]], \
                                           constant uint& rpgH [[buffer(8)]], constant float& eps [[buffer(9)]], \
                                           uint row [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
                                           uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup float red_ss[NSG]; \
  threadgroup float red_am[NSG]; \
  rms_adaln_q_impl<T, ROT, NSG, MAXG>(x, scale, shift, out, q, qs, D, rpgS, rpgH, eps, row, sg, lane, red_ss, red_am); \
}

#define KERNELS(S, T) \
kernel void rms_rope_##S(device T* x [[buffer(0)]], const device T* w [[buffer(1)]], const device T* f [[buffer(2)]], \
                         constant long* P [[buffer(3)]], constant float& eps [[buffer(4)]], \
                         uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup float part[TG / 32]; \
  rms_rope_row<T>(x, w, f, P, eps, row, tid, sg, lane, part); \
} \
kernel void na_rms_rope_##S(device T* qkv [[buffer(0)]], const device T* qw [[buffer(1)]], const device T* kw [[buffer(2)]], \
                            const device float* cs [[buffer(3)]], const device float* sn [[buffer(4)]], \
                            constant long* P [[buffer(5)]], constant float& eps [[buffer(6)]], \
                            uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { \
  na_rms_rope<T>(qkv, qw, kw, cs, sn, P, eps, gid, lane); \
} \
kernel void silu_mul_##S(device T* g [[buffer(0)]], const device T* u [[buffer(1)]], uint i [[thread_position_in_grid]]) { \
  silu_mul<T>(g, u, i); \
} \
kernel void gate_heads_mul_##S(device T* out [[buffer(0)]], const device T* gate [[buffer(1)]], constant uint& dh4 [[buffer(2)]], \
                               uint i [[thread_position_in_grid]]) { \
  gate_heads_mul<T>(out, gate, dh4, i); \
} \
LTX_GQ_PAIR(S, T, r, true) \
LTX_GQ_PAIR(S, T, n, false) \
LTX_AQ_ONE(S, T, r, true,  8, 4) LTX_AQ_ONE(S, T, n, false, 8, 4) \
LTX_AQ_ONE(S, T, r, true, 16, 4) LTX_AQ_ONE(S, T, n, false, 16, 4)
KERNELS(bf16, bfloat)
KERNELS(f16, half)
"""

_SUFFIX = {torch.bfloat16: "bf16", torch.float16: "f16"}


def _fn(name, dtype):
    return getattr(_lib, f"{name}_{_SUFFIX[dtype]}")


def _ready():
    from . import _caps
    r = _caps._kernel_ready.get("ltx2")
    if r is True:
        return True
    if r is False:
        return False
    return _caps.kernel_ready("ltx2", _verify)


def _q_ok():
    from . import _caps
    return fused_ok() and _caps._kernel_ready.get("ltx2_q") is not False


def _gate_heads_mul_q(x, gate, heads, dh, convrot, write_out):
    x, gate = x.contiguous(), gate.contiguous()
    D = x.shape[-1]
    rows = x.numel() // D
    nsg = 8 if D <= 8192 else 16
    q = torch.empty(rows, D, device=x.device, dtype=torch.int8)
    qs = torch.empty(rows, device=x.device, dtype=torch.float32)
    out = torch.empty_like(x) if write_out else x
    kname = f"gate_heads_mul_q_{nsg}_{_SUFFIX[x.dtype]}_{'r' if convrot else 'n'}_{'o' if write_out else 'n'}"
    getattr(_lib, kname)(x, gate, out, q, qs, D, heads, dh,
                         threads=(rows * nsg * 32, 1, 1), group_size=(nsg * 32, 1, 1))
    return (out if write_out else None), q, qs


def _rms_adaln_q_run(x, scale, shift, convrot, eps=1e-6):
    D = x.shape[-1]
    xc = x.contiguous()
    rows = xc.numel() // D
    sc = scale.contiguous().reshape(-1, D)
    sh = shift.contiguous().reshape(-1, D)
    rpgS, rpgH = rows // sc.shape[0], rows // sh.shape[0]
    out = torch.empty_like(xc)
    q = torch.empty(rows, D, device=x.device, dtype=torch.int8)
    qs = torch.empty(rows, device=x.device, dtype=torch.float32)
    nsg = 8 if D <= 8192 else 16
    kname = f"rms_adaln_q_{nsg}_{_SUFFIX[x.dtype]}_{'r' if convrot else 'n'}"
    getattr(_lib, kname)(xc, sc, sh, out, q, qs, D, rpgS, rpgH, float(eps),
                         threads=(rows * nsg * 32, 1, 1), group_size=(nsg * 32, 1, 1))
    return out.view_as(x), (convrot, q, qs)


def _rms_adaln_for(x, scale, shift, *linears, eps=1e-6):
    """rms_adaln(x, scale, shift) + pre-quantized (convrot, q, qs) when any target linear runs int8."""
    import comfy.quant_ops
    D = x.shape[-1]
    per_batch = (x.shape[0],) + (1,) * (x.dim() - 2) + (D,)
    if (x.device.type == "mps" and x.dtype in _SUFFIX and x.dim() >= 2
            and x.numel() > 0 and D <= 16384 and D % 256 == 0
            and scale.device == x.device and shift.device == x.device
            and scale.dtype == x.dtype and shift.dtype == x.dtype
            and scale.shape in (x.shape, per_batch) and shift.shape in (x.shape, per_batch)
            and _ready() and _q_ok()):
        convrot = quant_target(x, *linears)
        if convrot is not None:
            try:
                return _rms_adaln_q_run(x, scale, shift, convrot, eps=eps)
            except Exception as e:
                fused_failed("LTX2 rms_adaln_q", e)
    return comfy.quant_ops.ck.rms_adaln(x, scale, shift, eps), None


def _to_out_direct_linear(to_out):
    """Return to_out[0] when to_out is nn.Sequential(Linear, inactive Dropouts...) with no hooks."""
    if (isinstance(to_out, torch.nn.Sequential) and len(to_out) >= 1
            and not getattr(to_out, "_forward_hooks", None)
            and not getattr(to_out, "_forward_pre_hooks", None)
            and all(isinstance(m, torch.nn.Dropout) and not m.training for m in to_out[1:])):
        return to_out[0]
    return None


# --- transformer attention ---

def _norm_ok(norm, dim):
    return (norm.weight is not None and tuple(norm.normalized_shape) == (dim,)
            and not len(getattr(norm, "weight_function", ())) and not len(getattr(norm, "bias_function", ())))


def _rope_ok(x, freqs):
    if freqs is None:
        return False
    rot, split = freqs
    B, N, C = x.shape
    return (split and rot.device == x.device and rot.dtype == x.dtype and rot.is_contiguous()
            and rot.dim() == 6 and rot.shape[0] in (1, B)
            and rot.shape[1] == N and rot.shape[2] * rot.shape[3] * 2 == C and rot.shape[3] % 4 == 0
            and C % 8 == 0 and C <= 8 * 128 * 8)


def _rms_rope_(x, norm, freqs):
    import comfy.model_management
    rot = freqs[0]
    B, N, C = x.shape
    w = comfy.model_management.cast_to(norm.weight, dtype=x.dtype, device=x.device)
    _fn("rms_rope", x.dtype)(
        x, w, rot, [C, rot.shape[3], N, 0 if rot.shape[0] == 1 else N], float(norm.eps if norm.eps is not None else torch.finfo(x.dtype).eps),
        threads=(B * N * 128, 1, 1), group_size=(128, 1, 1))
    return x


def _attention_forward(self, x, context=None, mask=None, pe=None, k_pe=None, transformer_options={}):
    import comfy.ldm.modules.attention
    import comfy.model_management
    from comfy.ldm.lightricks.model import GuideAttentionMask, _attention_with_guide_mask
    from comfy.ldm.modules.attention import AttentionTensorContainer

    self_attn = context is None
    if (x.device.type != "mps" or x.dtype not in _SUFFIX or comfy.model_management.in_training or pe is None
            or (self_attn and transformer_options.get("stg_skip_self_attn", False))
            or not (_norm_ok(self.q_norm, self.heads * self.dim_head) and _norm_ok(self.k_norm, self.heads * self.dim_head))
            or not _ready()):
        return _orig["attention"](self, x, context, mask, pe, k_pe, transformer_options)
    context = x if context is None else context
    gate_logits = None
    if self_attn:
        with shared_activation(context):
            q = self.to_q(x)
            k = self.to_k(context)
            v = self.to_v(context)
            if self.to_gate_logits is not None:
                gate_logits = self.to_gate_logits(x)
    else:
        if self.to_gate_logits is not None:
            with shared_activation(x):
                q = self.to_q(x)
                gate_logits = self.to_gate_logits(x)
        else:
            q = self.to_q(x)
        with shared_activation(context):
            k = self.to_k(context)
            v = self.to_v(context)
    k_freqs = pe if k_pe is None else k_pe
    if not (q.is_contiguous() and k.is_contiguous() and _rope_ok(q, pe) and _rope_ok(k, k_freqs)):
        # same math as the stock forward, minus the q/k/v projections already done
        from comfy.ldm.lightricks.model import apply_rotary_emb, apply_rotary_emb_qk
        q, k = self.q_norm(q), self.k_norm(k)
        if k_pe is None and q.shape == k.shape:
            q, k = apply_rotary_emb_qk(q, k, pe)
        else:
            q, k = apply_rotary_emb(q, pe), apply_rotary_emb(k, k_freqs)
    else:
        _rms_rope_(q, self.q_norm, pe)
        _rms_rope_(k, self.k_norm, k_freqs)

    if isinstance(mask, GuideAttentionMask):
        out = _attention_with_guide_mask(q, k, v, self.heads, mask, attn_precision=self.attn_precision, transformer_options=transformer_options, preferred_attention=self.comfy_attention)
    else:
        q, k, v = AttentionTensorContainer(q), AttentionTensorContainer(k), AttentionTensorContainer(v)
        out = comfy.ldm.modules.attention.optimized_attention(q, k, v, self.heads, mask=mask, attn_precision=self.attn_precision, transformer_options=transformer_options, preferred_attention=self.comfy_attention)

    if gate_logits is not None:
        D = out.shape[-1]
        if (out.is_contiguous() and gate_logits.is_contiguous() and gate_logits.device == out.device
                and gate_logits.dtype == out.dtype and self.dim_head % 4 == 0
                and out.numel() == gate_logits.numel() * self.dim_head):
            out_lin = _to_out_direct_linear(self.to_out)
            if (out_lin is not None and D <= 16384 and D % 256 == 0 and self.dim_head % 8 == 0
                    and _q_ok()):
                fused = None
                try:
                    direct = direct_int8_target(out, out_lin)
                    if direct is not None:
                        w, convrot = direct
                        _, q8, qs = _gate_heads_mul_q(out, gate_logits, self.heads, self.dim_head, convrot, write_out=False)
                        return _int8_linear_from_q(q8, qs, w._qdata, w._params.scale, out_lin.bias, out.shape[:-1], out.dtype)
                    convrot = quant_target(out, out_lin)
                    if convrot is not None:
                        fused = _gate_heads_mul_q(out, gate_logits, self.heads, self.dim_head, convrot, write_out=True), convrot
                except Exception as e:
                    fused_failed("LTX2 attention gate", e)
                if fused is not None:
                    (a, q8, qs), convrot = fused
                    with shared_activation(a, (convrot, q8, qs)):
                        return self.to_out(a)
            _fn("gate_heads_mul", out.dtype)(out, gate_logits, self.dim_head // 4, threads=(out.numel() // 4, 1, 1))
        else:
            b, t, _ = out.shape
            out = out.view(b, t, self.heads, self.dim_head) * (2.0 * torch.sigmoid(gate_logits)).unsqueeze(-1)
            out = out.view(b, t, self.heads * self.dim_head)
    return self.to_out(out)


def _av_block_forward(
    self, x, v_context=None, a_context=None, attention_mask=None, v_timestep=None, a_timestep=None,
    v_pe=None, a_pe=None, v_cross_pe=None, a_cross_pe=None, v_cross_scale_shift_timestep=None,
    a_cross_scale_shift_timestep=None, v_cross_gate_timestep=None, a_cross_gate_timestep=None,
    transformer_options=None, self_attention_mask=None, v_prompt_timestep=None, a_prompt_timestep=None,
):
    """BasicAVTransformerBlock.forward with fused audio AdaLN and pre-quantized rms_adaln for INT8 blocks."""
    import comfy.ldm.common_dit
    import comfy.model_management
    if comfy.model_management.in_training:
        return _orig["av_block"](
            self, x, v_context=v_context, a_context=a_context, attention_mask=attention_mask,
            v_timestep=v_timestep, a_timestep=a_timestep, v_pe=v_pe, a_pe=a_pe,
            v_cross_pe=v_cross_pe, a_cross_pe=a_cross_pe,
            v_cross_scale_shift_timestep=v_cross_scale_shift_timestep,
            a_cross_scale_shift_timestep=a_cross_scale_shift_timestep,
            v_cross_gate_timestep=v_cross_gate_timestep, a_cross_gate_timestep=a_cross_gate_timestep,
            transformer_options=transformer_options, self_attention_mask=self_attention_mask,
            v_prompt_timestep=v_prompt_timestep, a_prompt_timestep=a_prompt_timestep,
        )

    if transformer_options is None:
        transformer_options = {}
    run_vx = transformer_options.get("run_vx", True)
    run_ax = transformer_options.get("run_ax", True)

    vx, ax = x
    run_ax = run_ax and ax.numel() > 0
    run_a2v = run_vx and transformer_options.get("a2v_cross_attn", True) and ax.numel() > 0
    run_v2a = run_ax and transformer_options.get("v2a_cross_attn", True)

    def _attn_projs(attn, self_attn=True):
        names = ("to_q", "to_k", "to_v", "to_gate_logits") if self_attn else ("to_q", "to_gate_logits")
        return tuple(p for n in names if (p := getattr(attn, n, None)) is not None)

    def _ff_proj(ff):
        net = getattr(ff, "net", None)
        if net is not None and len(net) > 0:
            p = getattr(net[0], "proj", None)
            if p is not None:
                return (p,)
        return ()

    # video
    if run_vx:
        vshift_msa, vscale_msa = self.get_ada_values(self.scale_shift_table, vx.shape[0], v_timestep, slice(0, 2))
        norm_vx, q_vx = _rms_adaln_for(vx, vscale_msa, vshift_msa, *_attn_projs(self.attn1))
        del vshift_msa, vscale_msa
        with shared_activation(norm_vx, q_vx):
            attn1_out = self.attn1(norm_vx, pe=v_pe, mask=self_attention_mask, transformer_options=transformer_options)
        del norm_vx, q_vx
        vgate_msa = self.get_ada_values(self.scale_shift_table, vx.shape[0], v_timestep, slice(2, 3))[0]
        vx.addcmul_(attn1_out, vgate_msa)
        del vgate_msa, attn1_out
        vx.add_(self._apply_text_cross_attention(
            vx, v_context, self.attn2, self.scale_shift_table,
            getattr(self, "prompt_scale_shift_table", None),
            v_timestep, v_prompt_timestep, attention_mask, transformer_options,
        ))

    # audio
    if run_ax:
        ashift_msa, ascale_msa = self.get_ada_values(self.audio_scale_shift_table, ax.shape[0], a_timestep, slice(0, 2))
        norm_ax, q_ax = _rms_adaln_for(ax, ascale_msa, ashift_msa, *_attn_projs(self.audio_attn1))
        del ashift_msa, ascale_msa
        with shared_activation(norm_ax, q_ax):
            attn1_out = self.audio_attn1(norm_ax, pe=a_pe, transformer_options=transformer_options)
        del norm_ax, q_ax
        agate_msa = self.get_ada_values(self.audio_scale_shift_table, ax.shape[0], a_timestep, slice(2, 3))[0]
        ax.addcmul_(attn1_out, agate_msa)
        del agate_msa, attn1_out
        ax.add_(self._apply_text_cross_attention(
            ax, a_context, self.audio_attn2, self.audio_scale_shift_table,
            getattr(self, "audio_prompt_scale_shift_table", None),
            a_timestep, a_prompt_timestep, attention_mask, transformer_options,
        ))

    # video - audio cross attention
    if run_a2v or run_v2a:
        ax_norm3 = comfy.ldm.common_dit.rms_norm(ax)

        if run_a2v:
            scale_ca_a, shift_ca_a = self.get_ada_values(
                self.scale_shift_table_a2v_ca_audio[:4, :], ax.shape[0], a_cross_scale_shift_timestep)[:2]
            scale_ca_v, shift_ca_v = self.get_ada_values(
                self.scale_shift_table_a2v_ca_video[:4, :], vx.shape[0], v_cross_scale_shift_timestep)[:2]

            vx_scaled, q_v = _rms_adaln_for(vx, scale_ca_v, shift_ca_v, *_attn_projs(self.audio_to_video_attn, False))
            ax_scaled = ax_norm3 * (1 + scale_ca_a) + shift_ca_a
            del scale_ca_v, shift_ca_v, scale_ca_a, shift_ca_a

            with shared_activation(vx_scaled, q_v):
                a2v_out = self.audio_to_video_attn(vx_scaled, context=ax_scaled, pe=v_cross_pe, k_pe=a_cross_pe, transformer_options=transformer_options)
            del vx_scaled, ax_scaled, q_v

            gate_out_a2v = self.get_ada_values(self.scale_shift_table_a2v_ca_video[4:, :], vx.shape[0], v_cross_gate_timestep)[0]
            vx.addcmul_(a2v_out, gate_out_a2v)
            del gate_out_a2v, a2v_out

        if run_v2a:
            scale_ca_a, shift_ca_a = self.get_ada_values(
                self.scale_shift_table_a2v_ca_audio[:4, :], ax.shape[0], a_cross_scale_shift_timestep)[2:4]
            scale_ca_v, shift_ca_v = self.get_ada_values(
                self.scale_shift_table_a2v_ca_video[:4, :], vx.shape[0], v_cross_scale_shift_timestep)[2:4]

            ax_scaled = ax_norm3 * (1 + scale_ca_a) + shift_ca_a
            vx_scaled, _ = _rms_adaln_for(vx, scale_ca_v, shift_ca_v)
            del scale_ca_v, shift_ca_v, scale_ca_a, shift_ca_a

            v2a_out = self.video_to_audio_attn(ax_scaled, context=vx_scaled, pe=a_cross_pe, k_pe=v_cross_pe, transformer_options=transformer_options)
            del ax_scaled, vx_scaled

            gate_out_v2a = self.get_ada_values(self.scale_shift_table_a2v_ca_audio[4:, :], ax.shape[0], a_cross_gate_timestep)[0]
            ax.addcmul_(v2a_out, gate_out_v2a)
            del gate_out_v2a, v2a_out

    # video feedforward
    if run_vx:
        vshift_mlp, vscale_mlp = self.get_ada_values(self.scale_shift_table, vx.shape[0], v_timestep, slice(3, 5))
        vx_scaled, q_vff = _rms_adaln_for(vx, vscale_mlp, vshift_mlp, *_ff_proj(self.ff))
        del vshift_mlp, vscale_mlp
        with shared_activation(vx_scaled, q_vff):
            ff_out = self.ff(vx_scaled)
        del vx_scaled, q_vff
        vgate_mlp = self.get_ada_values(self.scale_shift_table, vx.shape[0], v_timestep, slice(5, 6))[0]
        vx.addcmul_(ff_out, vgate_mlp)
        del vgate_mlp, ff_out

    # audio feedforward
    if run_ax:
        ashift_mlp, ascale_mlp = self.get_ada_values(self.audio_scale_shift_table, ax.shape[0], a_timestep, slice(3, 5))
        ax_scaled, q_aff = _rms_adaln_for(ax, ascale_mlp, ashift_mlp, *_ff_proj(self.audio_ff))
        del ashift_mlp, ascale_mlp
        with shared_activation(ax_scaled, q_aff):
            ff_out = self.audio_ff(ax_scaled)
        del ax_scaled, q_aff
        agate_mlp = self.get_ada_values(self.audio_scale_shift_table, ax.shape[0], a_timestep, slice(5, 6))[0]
        ax.addcmul_(ff_out, agate_mlp)
        del agate_mlp, ff_out

    return vx, ax


# --- diffusion VAE decoder ---

def _na_rms_rope_(qkv, num_heads, q_weight, k_weight, tables, split):
    """In place on the q/k parts of qkv [B, T, H, W, 3 * NH * 64], eps as comfy_kitchen.rms_rope_'s default."""
    B, T, H, W, _ = qkv.shape
    cs = torch.cat([c.reshape(-1) for c, _ in tables])
    sn = torch.cat([s.reshape(-1) for _, s in tables])
    _fn("na_rms_rope", qkv.dtype)(
        qkv, q_weight, k_weight, cs, sn, [T, H, W, num_heads, *(d // 2 for d in split), qkv.shape[-1]], 1e-6,
        threads=(B * T * H * W * num_heads * 2 * 32, 1, 1), group_size=(256, 1, 1))
    return qkv


def _na_attention_forward(self, x, pre=None, add_to=None):
    import comfy_kitchen
    import comfy.ldm.lightricks.vae.na_diffusion_decoder as nd

    if not (x.device.type == "mps" and x.dtype in _SUFFIX and self.head_dim == 64 and sum(self.rope_split) == 64
            and getattr(self.q_norm, "weight", None) is not None and getattr(self.k_norm, "weight", None) is not None
            and not getattr(self.q_norm, "weight_function", None) and not getattr(self.k_norm, "weight_function", None)
            and _ready()):
        return _orig["na_attention"](self, x, pre, add_to)
    batch, t, h, w, _ = x.shape
    inv_freqs = tuple(nd.rope_inv_freqs(d, self.rope_base, device=x.device) for d in self.rope_split)
    tables = nd._rope_tables((t, h, w), inv_freqs, x.device)
    qkv = torch.empty(batch, t, h, w, 3 * self.dim, dtype=x.dtype, device=x.device)
    chunk = max(1, (2 ** 25) // max(h * w * self.dim, 1))
    for t0 in range(0, t, chunk):
        sl = x[:, t0:t0 + chunk] if pre is None else pre(x[:, t0:t0 + chunk])
        qkv[:, t0:t0 + chunk] = self.qkv(sl)
    q_weight = (self.q_norm.weight.detach().to(device=x.device, dtype=torch.float32) * self.scale).to(x.dtype).contiguous()
    k_weight = self.k_norm.weight.detach().to(device=x.device, dtype=x.dtype).contiguous()
    _na_rms_rope_(qkv, self.num_heads, q_weight, k_weight, tables, self.rope_split)
    q, k, v = qkv.view(batch, t, h, w, 3, self.num_heads, self.head_dim).unbind(4)
    out = comfy_kitchen.na3d(q, k, v, list(self.kernel_size), None, 1.0)
    del q, k, v, qkv
    out = out.reshape(batch, t, h, w, self.dim)
    res = add_to if add_to is not None else torch.empty_like(out)
    for t0 in range(0, t, chunk):
        t1 = min(t0 + chunk, t)
        if add_to is not None:
            res[:, t0:t1] += self.proj(out[:, t0:t1])
        else:
            res[:, t0:t1] = self.proj(out[:, t0:t1])
    return res


def _silu_mul(g, u):
    """silu(g) * u into g; g and u fresh contiguous projections."""
    if not (g.device.type == "mps" and g.dtype in _SUFFIX and g.is_contiguous() and u.is_contiguous()
            and g.shape == u.shape and u.dtype == g.dtype and g.numel() % 4 == 0 and _ready()):
        return torch.nn.functional.silu(g) * u
    _fn("silu_mul", g.dtype)(g, u, threads=(g.numel() // 4, 1, 1))
    return g


def _swiglu_forward(self, x, pre=None, add_to=None):
    import comfy.ldm.lightricks.vae.na_diffusion_decoder as nd

    _, t, h, w, _ = x.shape
    chunk = max(1, nd.MLP_TOKEN_CHUNK // max(h * w, 1))
    out = add_to if add_to is not None else torch.empty_like(x)
    for t0 in range(0, t, chunk):
        t1 = min(t0 + chunk, t)
        sl = x[:, t0:t1] if pre is None else pre(x[:, t0:t1])
        with shared_activation(sl):
            g, u = self.w_gate(sl), self.w_up(sl)
        y = self.w_down(_silu_mul(g, u))
        if add_to is not None:
            out[:, t0:t1] += y
        else:
            out[:, t0:t1] = y
    return out


def _norm_modulate(s, norm, scale, shift):
    """modulate(norm(s), scale, shift) for per-batch scale/shift [B, 1, 1, 1, C], in one pass."""
    from . import fused_norm_mps
    if (s.device.type == "mps" and s.dtype in _SUFFIX
            and scale.device == s.device and shift.device == s.device
            and scale.dtype == s.dtype and shift.dtype == s.dtype
            and getattr(norm, "weight", None) is not None
            and not getattr(norm, "weight_function", None)
            and not getattr(norm, "bias_function", None)):
        eps = norm.eps if norm.eps is not None else torch.finfo(s.dtype).eps
        return fused_norm_mps.fused_rmsnorm_modulate(
            s, norm.weight.to(device=s.device, dtype=s.dtype), eps, scale, shift)
    import comfy.ldm.lightricks.vae.na_diffusion_decoder as nd
    return nd.modulate(norm(s), scale, shift)


def _diffusion_block_forward(self, x, latent_context, modulation):
    import comfy.ldm.lightricks.vae.na_diffusion_decoder as nd
    import comfy.ops

    # as upstream (4d988b64): cast the table to the modulation dtype/device, so a VAE Compute
    # Dtype that differs from the stored weights does not promote scale/shift to fp32
    table = comfy.ops.cast_to_input(self.scale_shift_table, modulation[0], copy=False)
    scale_msa, shift_msa, _, scale_mlp, shift_mlp, _, _ = [
        modulation[i] + table[i].view(1, 1, 1, 1, -1) for i in range(nd.AdaLNZero.NUM_CHUNKS)
    ]
    chunk = max(1, nd.MLP_TOKEN_CHUNK // max(x.shape[2] * x.shape[3], 1))
    for t0 in range(0, x.shape[1], chunk):
        x[:, t0:t0 + chunk] += self.context_proj(latent_context[:, t0:t0 + chunk])
    x = self.attn(x, pre=lambda s: _norm_modulate(s, self.norm1, scale_msa, shift_msa), add_to=x)
    return self.mlp(x, pre=lambda s: _norm_modulate(s, self.norm2, scale_mlp, shift_mlp), add_to=x)


def _verify():
    global _lib
    try:
        _lib = torch.mps.compile_shader(_MSL)
    except Exception as e:
        print(f"{TAG} shader did not compile; using the stock LTX ops: {e!r}")
        return False
    import comfy_kitchen.backends.eager.rope as er
    import comfy.ldm.lightricks.vae.na_diffusion_decoder as nd
    g = torch.Generator().manual_seed(0)
    errs = []
    # transformer q/k: one shared table (video, D 128), and a per-batch table (D 64)
    for B, Bt, N, H, Dh in ((1, 1, 37, 4, 128), (2, 2, 19, 3, 64)):
        x = (torch.randn(B, N, H * Dh, generator=g) * 3).to(torch.bfloat16)
        w = torch.randn(H * Dh, generator=g).to(torch.bfloat16)
        ang = torch.rand(Bt, N, H, Dh // 2, generator=g) * 6
        rot = torch.stack([ang.cos(), -ang.sin(), ang.sin(), ang.cos()], -1).reshape(Bt, N, H, Dh // 2, 2, 2).to(torch.bfloat16)
        xn = torch.nn.functional.rms_norm(x.float(), (H * Dh,), w.float(), 1e-5)
        ref = er.apply_rope_split_half1(xn.reshape(B, N, H, Dh), rot.float()).reshape(B, N, H * Dh)
        norm = torch.nn.RMSNorm(H * Dh, eps=1e-5, device="mps", dtype=torch.bfloat16)
        norm.weight.data.copy_(w)
        out = _rms_rope_(x.to("mps"), norm, (rot.to("mps"), True))
        errs.append(((out.cpu().float() - ref).norm() / ref.norm()).item())
    # VAE decoder q/k inside a qkv buffer, against comfy_kitchen's rms_rope_ on the per-token table
    B, T, H, W, NH = 2, 3, 5, 6, 2
    split = nd.default_rope_dim_split(64)
    qkv = (torch.randn(B, T, H, W, 3 * NH * 64, generator=g) * 2).to(torch.bfloat16)
    qw, kw = (torch.randn(64, generator=g).to(torch.bfloat16) for _ in range(2))
    tables = nd._rope_tables((T, H, W), tuple(nd.rope_inv_freqs(d, device="cpu") for d in split), "cpu")
    freqs = nd._rope_matrices_slice(tables, 0, T, H, W)
    ref = qkv.float().view(B, T * H * W, 3, NH, 64).clone()
    for b in range(B):
        er.rms_rope_(ref[b:b + 1, :, 0], ref[b:b + 1, :, 1], freqs, qw.float(), kw.float())
    out = _na_rms_rope_(qkv.to("mps"), NH, qw.to("mps"), kw.to("mps"), [(c.to("mps"), s.to("mps")) for c, s in tables], split)
    errs.append(((out.cpu().float().view_as(ref) - ref).norm() / ref.norm()).item())
    gt, up = (torch.randn(7, 64, generator=g).to(torch.bfloat16).to("mps") for _ in range(2))
    ref = torch.nn.functional.silu(gt.float()) * up.float()
    _fn("silu_mul", gt.dtype)(gt, up, threads=(gt.numel() // 4, 1, 1))
    errs.append(((gt.cpu().float() - ref.cpu()).norm() / ref.norm().cpu()).item())
    go = torch.randn(2, 5, 4 * 16, generator=g).to(torch.bfloat16).to("mps")
    gl = torch.randn(2, 5, 4, generator=g).to(torch.bfloat16).to("mps")
    gref = (go.float().view(2, 5, 4, 16) * (2.0 * torch.sigmoid(gl.float())).unsqueeze(-1)).view(2, 5, 64)
    _fn("gate_heads_mul", go.dtype)(go, gl, 16 // 4, threads=(go.numel() // 4, 1, 1))
    errs.append(((go.cpu().float() - gref.cpu()).norm() / gref.norm().cpu()).item())
    _verify_q(g)
    if not max(errs) < 0.01:
        print(f"{TAG} self-check mismatch (rel errs {[f'{e:.3g}' for e in errs]}); using the stock LTX ops.")
        return False
    return True


def _verify_q(g):
    """Verify fused gate_heads_mul_q and rms_adaln_q bit-exactness vs separate rotq."""
    from . import _caps
    from . import int8_linear_kernel_mps as I
    if not I._int8_ready():
        return
    ok = True
    try:
        D = 256
        # gate_heads_mul_q (4 heads x 64)
        gx = (torch.randn(2, 5, D, generator=g) * 2).to("mps", torch.bfloat16)
        gl = torch.randn(2, 5, 4, generator=g).to("mps", torch.bfloat16)
        plain = gx.clone()
        _fn("gate_heads_mul", plain.dtype)(plain, gl, 64 // 4, threads=(plain.numel() // 4, 1, 1))
        for rot in (True, False):
            o, q, s = _gate_heads_mul_q(gx, gl, 4, 64, rot, write_out=True)
            _, q2, s2 = _gate_heads_mul_q(gx, gl, 4, 64, rot, write_out=False)
            qr, sr = I._quantize_activation(plain.reshape(-1, D), rot)
            ok &= torch.equal(o, plain) and torch.equal(q, qr) and torch.equal(s, sr)
            ok &= torch.equal(q, q2) and torch.equal(s, s2)
        # rms_adaln_q (per-batch modulation)
        sc = (torch.randn(2, 1, D, generator=g) * 0.2).to("mps", torch.bfloat16)
        sh = (torch.randn(2, 1, D, generator=g) * 0.2).to("mps", torch.bfloat16)
        ref = (torch.nn.functional.rms_norm(gx.float(), (D,), eps=1e-6) * (1.0 + sc.float()) + sh.float())
        for rot in (True, False):
            o, (_, q, s) = _rms_adaln_q_run(gx, sc, sh, rot, eps=1e-6)
            qr, sr = I._quantize_activation(o.reshape(-1, D), rot)
            rel = ((o.float() - ref).norm() / ref.norm()).item()
            ok &= (rel < 0.01) and torch.equal(q, qr) and torch.equal(s, sr)
    except Exception as e:
        print(f"{TAG} fused *_q self-check raised ({e!r}).")
        ok = False
    if not ok:
        print(f"{TAG} fused *_q self-check mismatch; pre-quantized LTX2 paths disabled.")
        _caps.mark_kernel_failed("ltx2_q")


def install():
    global _installed
    if _installed or sys.platform != "darwin":
        return
    from . import _caps
    if not _caps.resolve("ASFP8_LTX2_FUSED", default_on=True, cap=_caps.has_compile_shader):
        return
    try:
        import comfy.ldm.lightricks.model as lm
        import comfy.ldm.lightricks.vae.na_diffusion_decoder as nd
    except Exception:
        return
    from . import _upstream
    na = "comfy.ldm.lightricks.vae.na_diffusion_decoder"
    targets = [
        ("attention", lm.CrossAttention, "comfy.ldm.lightricks.model:CrossAttention.forward", _attention_forward),
        ("na_attention", nd.NeighborhoodAttention3D, f"{na}:NeighborhoodAttention3D.forward", _na_attention_forward),
        ("swiglu", nd.SwiGLU, f"{na}:SwiGLU.forward", _swiglu_forward),
        ("diffusion_block", nd.DiffusionNABlock, f"{na}:DiffusionNABlock.forward", _diffusion_block_forward),
    ]
    try:
        import comfy.ldm.lightricks.av_model as av
        if hasattr(av, "BasicAVTransformerBlock"):
            targets.append(("av_block", av.BasicAVTransformerBlock,
                            "comfy.ldm.lightricks.av_model:BasicAVTransformerBlock.forward", _av_block_forward))
    except Exception:
        pass
    for name, cls, key, fn in targets:
        _orig[name] = cls.forward
        if _upstream.allow(key, cls.forward, TAG):
            cls.forward = fn
    _installed = True
    print(f"{TAG} LTX-2.x attention q/k RMSNorm + RoPE, gate+quant, AV block AdaLN+quant, and the diffusion VAE "
          f"decoder's norm/RoPE/SwiGLU fused on MPS (self-check on first use).")
