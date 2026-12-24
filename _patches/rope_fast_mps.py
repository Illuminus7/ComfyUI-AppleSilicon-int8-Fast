"""Patch #21: fused RoPE (all 8 apply_rope*) and fused RMSNorm+RoPE (all 8 rms_rope*) on MPS.

Replaces comfy_kitchen's eager MPS fallback (~3-10 launches per call) with single-pass
compile_shader Metal kernels:
- Full 100%-occupied pair-indexed RoPE (no idle threads on D=64/128) with native strided
  input support (eliminating `.contiguous()` copies on transposed [B,H,L,D] attention views)
  and fused Q+K launches that read `freqs_cis` once across all heads.
- In-place variants (`apply_rope*_`, `rms_rope*_`) mutating strided QKV views directly after
  `check_rope_inplace`.
- Unified single-pass `rms_rope*` covering all 8 comfy_kitchen ops (interleaved + split-half,
  out-of-place + in-place, BHND + BNHD, GQA, partial `rot_dim`, fp32/bf16/f16 `freqs_cis`,
  D in 64/128/256) with fp32 accumulation throughout.

Pure elementwise / simdgroup reductions: runs on M1+ with no Metal-4.1 requirement.
DEFAULT ON (ASFP8_ROPE_FAST=off disables).
"""
from __future__ import annotations

import torch

from ._common import training

TAG = "[AppleSilicon-int8-Fast/rope-fast]"

_MSL_BASE = r"""
#include <metal_stdlib>
using namespace metal;
constant constexpr uint TG = 256;
constant constexpr uint SG_PER_TG = 8;

// 100%-occupied pair-indexed RoPE with arbitrary [B, H, L, D] input/output strides (stride(-1) == 1).
kernel void apply_rope_strided(
    device const @T@*   x    [[buffer(0)]],
    device const float* fr   [[buffer(1)]],
    device       @T@*   out  [[buffer(2)]],
    constant long*      meta [[buffer(3)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint  lid   [[thread_index_in_threadgroup]])
{
    const ulong B     = ulong(meta[0]);
    const ulong H     = ulong(meta[1]);
    const ulong L     = ulong(meta[2]);
    const ulong halfD = ulong(meta[3]);
    const ulong sb    = ulong(meta[4]);
    const ulong sh    = ulong(meta[5]);
    const ulong sl    = ulong(meta[6]);
    const ulong osb   = ulong(meta[7]);
    const ulong osh   = ulong(meta[8]);
    const ulong osl   = ulong(meta[9]);
    const ulong fbs   = ulong(meta[10]);
    const ulong fls   = ulong(meta[11]);
    const ulong ny    = ulong(meta[12]);
    const int   split = int(meta[13]);

    const ulong total = B * H * L * halfD;
    const ulong idx   = (ulong(tgpig.z) * ny + ulong(tgpig.y)) * ulong(TG) + ulong(lid);
    if (idx >= total) return;

    const ulong p   = idx % halfD;
    const ulong row = idx / halfD;
    const ulong l   = row % L;
    const ulong bh  = row / L;
    const ulong h   = bh % H;
    const ulong b   = bh / H;

    const ulong xbase = b * sb + h * sh + l * sl;
    const ulong obase = b * osb + h * osh + l * osl;
    const ulong fo    = b * fbs + l * fls + p * 4ul;
    const float4 f    = *(device const float4*)(fr + fo);

    const uint ia = (split == 0) ? uint(2ul * p) : uint(p);
    const uint ib = (split == 0) ? uint(2ul * p + 1ul) : uint(p + halfD);
    const float a  = float(x[xbase + ia]);
    const float b_ = float(x[xbase + ib]);
    out[obase + ia] = @T@(f.x * a + f.y * b_);
    out[obase + ib] = @T@(f.z * a + f.w * b_);
}

// Fused Q+K RoPE: loads each 2x2 rotation matrix once per (b, l, p) and rotates all Hq + Hk heads.
kernel void apply_rope_qk_fused(
    device const @T@*   xq   [[buffer(0)]],
    device const @T@*   xk   [[buffer(1)]],
    device const float* fr   [[buffer(2)]],
    device       @T@*   oq   [[buffer(3)]],
    device       @T@*   ok   [[buffer(4)]],
    constant long*      meta [[buffer(5)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint  lid   [[thread_index_in_threadgroup]])
{
    const ulong B     = ulong(meta[0]);
    const uint  Hq    = uint(meta[1]);
    const uint  Hk    = uint(meta[2]);
    const ulong L     = ulong(meta[3]);
    const ulong halfD = ulong(meta[4]);
    const ulong qsb   = ulong(meta[5]);
    const ulong qsh   = ulong(meta[6]);
    const ulong qsl   = ulong(meta[7]);
    const ulong ksb   = ulong(meta[8]);
    const ulong ksh   = ulong(meta[9]);
    const ulong ksl   = ulong(meta[10]);
    const ulong oqsb  = ulong(meta[11]);
    const ulong oqsh  = ulong(meta[12]);
    const ulong oqsl  = ulong(meta[13]);
    const ulong oksb  = ulong(meta[14]);
    const ulong oksh  = ulong(meta[15]);
    const ulong oksl  = ulong(meta[16]);
    const ulong fbs   = ulong(meta[17]);
    const ulong fls   = ulong(meta[18]);
    const ulong ny    = ulong(meta[19]);
    const int   split = int(meta[20]);

    const ulong total = B * L * halfD;
    const ulong idx   = (ulong(tgpig.z) * ny + ulong(tgpig.y)) * ulong(TG) + ulong(lid);
    if (idx >= total) return;

    const ulong p  = idx % halfD;
    const ulong bl = idx / halfD;
    const ulong l  = bl % L;
    const ulong b  = bl / L;

    const ulong fo = b * fbs + l * fls + p * 4ul;
    const float4 f = *(device const float4*)(fr + fo);

    const uint ia = (split == 0) ? uint(2ul * p) : uint(p);
    const uint ib = (split == 0) ? uint(2ul * p + 1ul) : uint(p + halfD);

    ulong qin  = b * qsb + l * qsl;
    ulong qout = b * oqsb + l * oqsl;
    for (uint h = 0; h < Hq; ++h, qin += qsh, qout += oqsh) {
        const float a  = float(xq[qin + ia]);
        const float b_ = float(xq[qin + ib]);
        oq[qout + ia] = @T@(f.x * a + f.y * b_);
        oq[qout + ib] = @T@(f.z * a + f.w * b_);
    }
    ulong kin  = b * ksb + l * ksl;
    ulong kout = b * oksb + l * oksl;
    for (uint h = 0; h < Hk; ++h, kin += ksh, kout += oksh) {
        const float a  = float(xk[kin + ia]);
        const float b_ = float(xk[kin + ib]);
        ok[kout + ia] = @T@(f.x * a + f.y * b_);
        ok[kout + ib] = @T@(f.z * a + f.w * b_);
    }
}

// Single-pass 1-simdgroup-per-row RMSNorm + RoPE (interleaved or split-half, full or partial rot_dim).
// Supports D = 64 (E=2), 128 (E=4), 256 (E=8); works identically for out-of-place and in-place (xout == xin).
template <typename T, typename FT, int E>
inline void rms_rope_row_impl(const device T* xin, device T* xout, const device T* w,
                              const device FT* fs, uint half_, uint split, uint has_w,
                              float eps, uint lane) {
    const uint e = lane * uint(E);
    float v[E];
    float ss = 0.0f;
    #pragma clang loop unroll(full)
    for (short c = 0; c < E; ++c) {
        float val = float(xin[e + uint(c)]);
        v[c] = val;
        ss += val * val;
    }
    const float inv = rsqrt(simd_sum(ss) / float(32 * E) + eps);
    #pragma clang loop unroll(full)
    for (short c = 0; c < E; ++c) {
        v[c] *= inv;
        if (has_w) v[c] *= float(w[e + uint(c)]);
    }
    if (split == 0u) {
        // Interleaved: (2p, 2p+1) are adjacent in the same lane (E in {2, 4, 8}), zero shuffles.
        #pragma clang loop unroll(full)
        for (short c = 0; c < E; c += 2) {
            const uint p = (e + uint(c)) >> 1;
            if (p < half_) {
                const device FT* fr = fs + ulong(p) * 4ul;
                const float a = v[c], b_ = v[c + 1];
                v[c]     = float(fr[0]) * a + float(fr[1]) * b_;
                v[c + 1] = float(fr[2]) * a + float(fr[3]) * b_;
            }
        }
    } else {
        // Split-half: caller guarantees half_ % E == 0.
        const uint hl = half_ / uint(E);
        const bool lo = e < half_;
        const bool hi = !lo && e < 2u * half_;
        const ushort partner = ushort(lo ? (lane + hl) : (hi ? (lane - hl) : lane));
        float pv[E];
        #pragma clang loop unroll(full)
        for (short c = 0; c < E; ++c) pv[c] = simd_shuffle(v[c], partner);
        if (lo || hi) {
            const uint i0 = lo ? e : (e - half_);
            #pragma clang loop unroll(full)
            for (short c = 0; c < E; ++c) {
                const device FT* fr = fs + ulong(i0 + uint(c)) * 4ul;
                v[c] = lo ? (float(fr[0]) * v[c] + float(fr[1]) * pv[c])
                          : (float(fr[2]) * pv[c] + float(fr[3]) * v[c]);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (short c = 0; c < E; ++c) xout[e + uint(c)] = T(v[c]);
}

template <typename T, typename FT>
inline void dispatch_rms_rope_row(const device T* xin, device T* xout, const device T* w,
                                  const device FT* fs, uint D, uint half_, uint split, uint has_w,
                                  float eps, uint lane) {
    if (D == 128u)      rms_rope_row_impl<T, FT, 4>(xin, xout, w, fs, half_, split, has_w, eps, lane);
    else if (D == 64u)  rms_rope_row_impl<T, FT, 2>(xin, xout, w, fs, half_, split, has_w, eps, lane);
    else                rms_rope_row_impl<T, FT, 8>(xin, xout, w, fs, half_, split, has_w, eps, lane);
}

#define RMS_ROPE_KERNELS(FSUF, FT) \
kernel void rms_rope1_##FSUF( \
    const device @T@* x    [[buffer(0)]], \
    device       @T@* out  [[buffer(1)]], \
    const device FT*  fr   [[buffer(2)]], \
    const device @T@* w    [[buffer(3)]], \
    constant long*    meta [[buffer(4)]], \
    constant float&   eps  [[buffer(5)]], \
    uint3 tgpig [[threadgroup_position_in_grid]], \
    uint  sgid  [[simdgroup_index_in_threadgroup]], \
    uint  lane  [[thread_index_in_simdgroup]]) \
{ \
    const ulong B     = ulong(meta[0]); \
    const ulong H     = ulong(meta[1]); \
    const ulong L     = ulong(meta[2]); \
    const uint  D     = uint(meta[3]); \
    const uint  half_ = uint(meta[4]); \
    const ulong sb    = ulong(meta[5]); \
    const ulong sh    = ulong(meta[6]); \
    const ulong sl    = ulong(meta[7]); \
    const ulong osb   = ulong(meta[8]); \
    const ulong osh   = ulong(meta[9]); \
    const ulong osl   = ulong(meta[10]); \
    const ulong fbs   = ulong(meta[11]); \
    const ulong fls   = ulong(meta[12]); \
    const ulong ny    = ulong(meta[13]); \
    const uint  split = uint(meta[14]); \
    const uint  has_w = uint(meta[15]); \
    const ulong rows  = B * H * L; \
    const ulong row   = (ulong(tgpig.z) * ny + ulong(tgpig.y)) * ulong(SG_PER_TG) + ulong(sgid); \
    if (row >= rows) return; \
    const ulong l  = row % L; \
    const ulong bh = row / L; \
    const ulong h  = bh % H; \
    const ulong b  = bh / H; \
    const device @T@* xin  = x + b * sb + h * sh + l * sl; \
    device       @T@* xout = out + b * osb + h * osh + l * osl; \
    const device FT*  fs   = fr + b * fbs + l * fls; \
    dispatch_rms_rope_row<@T@, FT>(xin, xout, w, fs, D, half_, split, has_w, eps, lane); \
} \
kernel void rms_rope_qk_##FSUF( \
    const device @T@* q    [[buffer(0)]], \
    const device @T@* k    [[buffer(1)]], \
    device       @T@* oq   [[buffer(2)]], \
    device       @T@* ok   [[buffer(3)]], \
    const device FT*  fr   [[buffer(4)]], \
    const device @T@* qw   [[buffer(5)]], \
    const device @T@* kw   [[buffer(6)]], \
    constant long*    meta [[buffer(7)]], \
    constant float&   eps  [[buffer(8)]], \
    uint3 tgpig [[threadgroup_position_in_grid]], \
    uint  sgid  [[simdgroup_index_in_threadgroup]], \
    uint  lane  [[thread_index_in_simdgroup]]) \
{ \
    const ulong B      = ulong(meta[0]); \
    const ulong Hq     = ulong(meta[1]); \
    const ulong Hk     = ulong(meta[2]); \
    const ulong L      = ulong(meta[3]); \
    const uint  D      = uint(meta[4]); \
    const uint  half_  = uint(meta[5]); \
    const ulong qsb    = ulong(meta[6]); \
    const ulong qsh    = ulong(meta[7]); \
    const ulong qsl    = ulong(meta[8]); \
    const ulong ksb    = ulong(meta[9]); \
    const ulong ksh    = ulong(meta[10]); \
    const ulong ksl    = ulong(meta[11]); \
    const ulong oqsb   = ulong(meta[12]); \
    const ulong oqsh   = ulong(meta[13]); \
    const ulong oqsl   = ulong(meta[14]); \
    const ulong oksb   = ulong(meta[15]); \
    const ulong oksh   = ulong(meta[16]); \
    const ulong oksl   = ulong(meta[17]); \
    const ulong fbs    = ulong(meta[18]); \
    const ulong fls    = ulong(meta[19]); \
    const ulong ny     = ulong(meta[20]); \
    const uint  split  = uint(meta[21]); \
    const uint  has_qw = uint(meta[22]); \
    const uint  has_kw = uint(meta[23]); \
    const ulong q_rows = B * Hq * L; \
    const ulong total  = q_rows + B * Hk * L; \
    const ulong row    = (ulong(tgpig.z) * ny + ulong(tgpig.y)) * ulong(SG_PER_TG) + ulong(sgid); \
    if (row >= total) return; \
    if (row < q_rows) { \
        const ulong l  = row % L; \
        const ulong bh = row / L; \
        const ulong h  = bh % Hq; \
        const ulong b  = bh / Hq; \
        const device @T@* xin  = q + b * qsb + h * qsh + l * qsl; \
        device       @T@* xout = oq + b * oqsb + h * oqsh + l * oqsl; \
        const device FT*  fs   = fr + b * fbs + l * fls; \
        dispatch_rms_rope_row<@T@, FT>(xin, xout, qw, fs, D, half_, split, has_qw, eps, lane); \
    } else { \
        const ulong kr = row - q_rows; \
        const ulong l  = kr % L; \
        const ulong bh = kr / L; \
        const ulong h  = bh % Hk; \
        const ulong b  = bh / Hk; \
        const device @T@* xin  = k + b * ksb + h * ksh + l * ksl; \
        device       @T@* xout = ok + b * oksb + h * oksh + l * oksl; \
        const device FT*  fs   = fr + b * fbs + l * fls; \
        dispatch_rms_rope_row<@T@, FT>(xin, xout, kw, fs, D, half_, split, has_kw, eps, lane); \
    } \
}
"""

_MSL_T = {torch.float16: "half", torch.bfloat16: "bfloat", torch.float32: "float"}
_TG = 256
_SG_PER_TG = 8
_NY = 32768
_libs: dict[str, object] = {}
_warned = False

# per-call backend trace; the tests read its tail
_backend_events: list[tuple] = []   # (fn_name, "kernel"|"fallback", tuple(shape))
_MAX_EVENTS = 4096                  # bounded: RoPE fires every block, for whole sessions

_orig: dict = {}                    # name -> original eager fn, used by the fallback


def _record(name, backend, shape):
    _backend_events.append((name, backend, tuple(shape)))
    if len(_backend_events) > _MAX_EVENTS:
        del _backend_events[:-_MAX_EVENTS // 2]   # keep the most-recent half


def _last_backend():
    """Convenience for single-call tests: backend of the most recent event."""
    return _backend_events[-1][1] if _backend_events else "fallback"


def _get_lib(dtype):
    t = _MSL_T[dtype]
    lib = _libs.get(t)
    if lib is None:
        tail = "RMS_ROPE_KERNELS(f32, float)\n"
        if t != "float":
            tail += f"RMS_ROPE_KERNELS(t, {t})\n"
        src = _MSL_BASE.replace("@T@", t) + "\n" + tail
        lib = torch.mps.compile_shader(src)
        _libs[t] = lib
    return lib


def _check_inplace(*xs, readonly=()):
    """Enforce comfy_kitchen's exact in-place autograd & aliasing contract before mutating."""
    try:
        from comfy_kitchen._rope_utils import check_rope_inplace
        check_rope_inplace(*xs, readonly=readonly)
    except ImportError:
        pass


def _reference_interleaved(x, freqs_cis):
    """Formula reference for apply_rope1 (interleaved). Diagnostic only: the tests'
    oracle is the captured real eager op."""
    x_ = x.to(dtype=freqs_cis.dtype).reshape(*x.shape[:-1], -1, 1, 2)
    f = freqs_cis
    if x_.shape[2] != 1 and f.shape[2] != 1 and x_.shape[2] != f.shape[2]:
        f = f[:, :, :x_.shape[2]]
    out = f[..., 0] * x_[..., 0]
    out = out + f[..., 1] * x_[..., 1]
    return out.reshape(*x.shape).type_as(x)


def _reference_split_half(x, freqs_cis):
    """Formula reference for apply_rope_split_half1. Diagnostic only."""
    t_ = x.reshape(*x.shape[:-1], 2, -1).movedim(-2, -1).unsqueeze(-2).to(freqs_cis.dtype)
    t_out = freqs_cis[..., 0] * t_[..., 0] + freqs_cis[..., 1] * t_[..., 1]
    return t_out.movedim(-1, -2).reshape(*x.shape).type_as(x)


def _fallback1(name, x, freqs_cis):
    _record(name, "fallback", x.shape)
    return _orig[name](x, freqs_cis)


def _prep_table(freqs_cis, halfD, L, B=1):
    """Validate and flatten an fp32 rotation table for apply_rope* -> (fr, fbs, fls) or None."""
    if freqs_cis.dtype != torch.float32:
        return None
    fs = freqs_cis.shape
    if len(fs) < 4 or fs[-1] != 2 or fs[-2] != 2 or fs[-3] != halfD:
        return None
    Lf = int(fs[-4])
    if Lf != 1 and Lf < L:
        return None
    if len(fs) == 6:
        if int(fs[1]) != 1 or int(fs[0]) not in (1, B):
            return None
        Bf = int(fs[0])
    else:
        if any(int(d) != 1 for d in fs[:-4]):
            return None
        Bf = 1
    fr = freqs_cis.reshape(Bf, Lf, halfD, 4).contiguous()
    if fr.storage_offset() % 4 != 0:
        fr = fr.clone()
    fls = 0 if Lf == 1 else halfD * 4
    fbs = 0 if Bf == 1 else Lf * halfD * 4
    return fr, fbs, fls


def _launch_strided(x, fr, fbs, fls, halfD, split, out=None):
    """Launch 100%-occupied pair-indexed RoPE directly on strided [B, H, L, D] views."""
    B, H, L, D = x.shape
    if x.stride(-1) != 1:
        x = x.contiguous()
    if out is None:
        out = torch.empty((B, H, L, D), device=x.device, dtype=x.dtype)
    sb, sh, sl = x.stride()[:3]
    osb, osh, osl = out.stride()[:3]
    total_pairs = B * H * L * halfD
    ntg = (total_pairs + _TG - 1) // _TG
    ny = min(ntg, _NY)
    nz = (ntg + ny - 1) // ny
    meta = [int(B), int(H), int(L), int(halfD),
            int(sb), int(sh), int(sl), int(osb), int(osh), int(osl),
            int(fbs), int(fls), int(ny), int(split)]
    _get_lib(x.dtype).apply_rope_strided(
        x, fr, out, meta, threads=(_TG, ny, nz), group_size=(_TG, 1, 1))
    return out


def _launch_qk(xq, xk, fr, fbs, fls, halfD, split, inplace=False):
    """Launch fused Q+K RoPE reading each 2x2 rotation matrix once across all Hq + Hk heads."""
    B, Hq, L, D = xq.shape
    Hk = xk.shape[1]
    if not inplace:
        if xq.stride(-1) != 1:
            xq = xq.contiguous()
        if xk.stride(-1) != 1:
            xk = xk.contiguous()
        oq = torch.empty((B, Hq, L, D), device=xq.device, dtype=xq.dtype)
        ok = torch.empty((B, Hk, L, D), device=xk.device, dtype=xk.dtype)
    else:
        oq, ok = xq, xk
    qsb, qsh, qsl = xq.stride()[:3]
    ksb, ksh, ksl = xk.stride()[:3]
    oqsb, oqsh, oqsl = oq.stride()[:3]
    oksb, oksh, oksl = ok.stride()[:3]
    total = B * L * halfD
    ntg = (total + _TG - 1) // _TG
    ny = min(ntg, _NY)
    nz = (ntg + ny - 1) // ny
    meta = [int(B), int(Hq), int(Hk), int(L), int(halfD),
            int(qsb), int(qsh), int(qsl), int(ksb), int(ksh), int(ksl),
            int(oqsb), int(oqsh), int(oqsl), int(oksb), int(oksh), int(oksl),
            int(fbs), int(fls), int(ny), int(split)]
    _get_lib(xq.dtype).apply_rope_qk_fused(
        xq, xk, fr, oq, ok, meta, threads=(_TG, ny, nz), group_size=(_TG, 1, 1))
    return oq, ok


def _rope_fused(name, x, freqs_cis, split, inplace=False):
    global _warned
    if inplace:
        _check_inplace(x, readonly=(freqs_cis,))
    if (x.device.type != "mps" or x.dtype not in _MSL_T
            or freqs_cis.device != x.device or x.numel() == 0 or x.dim() != 4
            or (inplace and x.stride(-1) != 1) or training(x)):
        return _fallback1(name, x, freqs_cis)
    try:
        B, H, L, D = x.shape
        if D % 2 != 0:
            return _fallback1(name, x, freqs_cis)
        halfD = D // 2
        prep = _prep_table(freqs_cis, halfD, L, B=B)
        if prep is None:
            return _fallback1(name, x, freqs_cis)
        fr, fbs, fls = prep
        out = _launch_strided(x, fr, fbs, fls, halfD, split, out=x if inplace else None)
        _record(name, "kernel", x.shape)
        return out
    except Exception as e:
        if not _warned:
            print(f"{TAG} kernel error ({e}); falling back to eager rope.", flush=True)
            _warned = True
        return _fallback1(name, x, freqs_cis)


def _rope_fused_pair(pair_name, single_name, xq, xk, freqs_cis, split, inplace=False):
    global _warned
    if inplace:
        _check_inplace(xq, xk, readonly=(freqs_cis,))
    if (xq.device.type == "mps" and xk.device == xq.device and freqs_cis.device == xq.device
            and xq.dtype in _MSL_T and xk.dtype == xq.dtype
            and xq.dim() == 4 and xk.dim() == 4 and xq.numel() > 0 and xk.numel() > 0
            and xq.shape[0] == xk.shape[0] and xq.shape[2] == xk.shape[2] and xq.shape[3] == xk.shape[3]
            and xq.shape[3] % 2 == 0 and not training(xq, xk)
            and (not inplace or (xq.stride(-1) == 1 and xk.stride(-1) == 1))):
        B, Hq, L, D = xq.shape
        halfD = D // 2
        if B * L * halfD >= 4096:
            try:
                prep = _prep_table(freqs_cis, halfD, L, B=B)
                if prep is not None:
                    fr, fbs, fls = prep
                    oq, ok = _launch_qk(xq, xk, fr, fbs, fls, halfD, split, inplace=inplace)
                    _record(single_name, "kernel", xq.shape)
                    _record(single_name, "kernel", xk.shape)
                    return oq, ok
            except Exception as e:
                if not _warned:
                    print(f"{TAG} QK kernel error ({e}); falling back to single-tensor path.", flush=True)
                    _warned = True
    return (_rope_fused(single_name, xq, freqs_cis, split, inplace=inplace),
            _rope_fused(single_name, xk, freqs_cis, split, inplace=inplace))


def apply_rope1_fused(x, freqs_cis):
    return _rope_fused("apply_rope1", x, freqs_cis, split=0, inplace=False)


def apply_rope_split_half1_fused(x, freqs_cis):
    return _rope_fused("apply_rope_split_half1", x, freqs_cis, split=1, inplace=False)


def apply_rope_fused_pair(xq, xk, freqs_cis):
    return _rope_fused_pair("apply_rope", "apply_rope1", xq, xk, freqs_cis, split=0, inplace=False)


def apply_rope_split_half_fused_pair(xq, xk, freqs_cis):
    return _rope_fused_pair("apply_rope_split_half", "apply_rope_split_half1",
                            xq, xk, freqs_cis, split=1, inplace=False)


def apply_rope1_inplace_fused(x, freqs_cis):
    return _rope_fused("apply_rope1_", x, freqs_cis, split=0, inplace=True)


def apply_rope_split_half1_inplace_fused(x, freqs_cis):
    return _rope_fused("apply_rope_split_half1_", x, freqs_cis, split=1, inplace=True)


def apply_rope_inplace_fused_pair(xq, xk, freqs_cis):
    return _rope_fused_pair("apply_rope_", "apply_rope1_", xq, xk, freqs_cis, split=0, inplace=True)


def apply_rope_split_half_inplace_fused_pair(xq, xk, freqs_cis):
    return _rope_fused_pair("apply_rope_split_half_", "apply_rope_split_half1_",
                            xq, xk, freqs_cis, split=1, inplace=True)


# ---------------------------------------------------------------------------
# Unified single-pass RMSNorm + RoPE (all 8 comfy_kitchen rms_rope* ops)
# ---------------------------------------------------------------------------

def _detect_rms_rope_layout(x, freqs_cis, rot_dim):
    """Detect BHND vs BNHD and validate shapes/dtypes -> (bnhd, half, fr, fbs, fls, fsuf) or None."""
    if x.dim() != 4 or freqs_cis.dim() != 6:
        return None
    D = int(x.shape[3])
    if D not in (64, 128, 256):
        return None
    rot = int(rot_dim) if rot_dim else D
    if rot <= 0 or rot > D or rot % 2 != 0:
        return None
    half = rot // 2
    fs = freqs_cis.shape
    if fs[3:] != (half, 2, 2):
        return None
    if freqs_cis.dtype == torch.float32:
        fsuf = "f32"
    elif freqs_cis.dtype == x.dtype:
        fsuf = "t"
    else:
        return None
    B = int(x.shape[0])
    Bf = int(fs[0])
    if Bf not in (1, B):
        return None
    # BHND: x is [B, H, L, D], freqs is [Bf, 1, Lf, half, 2, 2] (Lf == 1 or Lf >= L via trim_rope_freqs)
    if int(fs[1]) == 1 and (int(fs[2]) == 1 or int(fs[2]) >= int(x.shape[2])):
        Lf = int(fs[2])
        bnhd = False
    # BNHD: x is [B, L, H, D], freqs is [Bf, Lf, 1, half, 2, 2]
    elif int(fs[2]) == 1 and (int(fs[1]) == 1 or int(fs[1]) >= int(x.shape[1])):
        Lf = int(fs[1])
        bnhd = True
    else:
        return None
    fr = freqs_cis.reshape(Bf, Lf, half, 4).contiguous()
    fls = 0 if Lf == 1 else half * 4
    fbs = 0 if Bf == 1 else Lf * half * 4
    return bnhd, half, fr, fbs, fls, fsuf


def _prep_rms_scale(scale, x, D):
    if scale is None:
        return x, 0
    if (not isinstance(scale, torch.Tensor) or scale.device != x.device
            or scale.dtype != x.dtype or scale.numel() != D):
        return None
    return scale.contiguous(), 1


def _rms_rope1_fused(name, x, freqs_cis, scale, epsilon=1e-6, *, split=0, inplace=False, rot_dim=0):
    global _warned
    if inplace:
        _check_inplace(x, readonly=(freqs_cis,) if scale is None else (freqs_cis, scale))
    if (x.device.type != "mps" or x.dtype not in _MSL_T or freqs_cis.device != x.device
            or x.numel() == 0 or (inplace and x.stride(-1) != 1) or training(x, scale)):
        _record(name, "fallback", x.shape)
        return _orig[name](x, freqs_cis, scale, epsilon=epsilon)
    try:
        layout = _detect_rms_rope_layout(x, freqs_cis, rot_dim)
        if layout is None:
            _record(name, "fallback", x.shape)
            return _orig[name](x, freqs_cis, scale, epsilon=epsilon)
        bnhd, half, fr, fbs, fls, fsuf = layout
        D = int(x.shape[3])
        E = D // 32
        if split and (half % E != 0):
            _record(name, "fallback", x.shape)
            return _orig[name](x, freqs_cis, scale, epsilon=epsilon)
        sp = _prep_rms_scale(scale, x, D)
        if sp is None:
            _record(name, "fallback", x.shape)
            return _orig[name](x, freqs_cis, scale, epsilon=epsilon)
        wbuf, has_w = sp
        if x.stride(-1) != 1:
            x = x.contiguous()
        out = x if inplace else torch.empty(x.shape, device=x.device, dtype=x.dtype)
        B = int(x.shape[0])
        if bnhd:
            L, H = int(x.shape[1]), int(x.shape[2])
            sb, sl, sh = x.stride()[:3]
            osb, osl, osh = out.stride()[:3]
        else:
            H, L = int(x.shape[1]), int(x.shape[2])
            sb, sh, sl = x.stride()[:3]
            osb, osh, osl = out.stride()[:3]
        rows = B * H * L
        ntg = (rows + _SG_PER_TG - 1) // _SG_PER_TG
        ny = min(ntg, _NY)
        nz = (ntg + ny - 1) // ny
        meta = [B, H, L, D, half, int(sb), int(sh), int(sl),
                int(osb), int(osh), int(osl), int(fbs), int(fls), int(ny),
                int(split), int(has_w)]
        getattr(_get_lib(x.dtype), f"rms_rope1_{fsuf}")(
            x, out, fr, wbuf, meta, float(epsilon),
            threads=(_TG, ny, nz), group_size=(_TG, 1, 1))
        _record(name, "kernel", x.shape)
        return out
    except Exception as e:
        if not _warned:
            print(f"{TAG} rms_rope kernel error ({e}); falling back to eager.", flush=True)
            _warned = True
        _record(name, "fallback", x.shape)
        return _orig[name](x, freqs_cis, scale, epsilon=epsilon)


def _rms_rope_pair_fused(name, q, k, freqs_cis, q_scale, k_scale=None, epsilon=1e-6,
                         *, split=0, inplace=False, rot_dim=0):
    global _warned
    ks = q_scale if k_scale is None else k_scale
    if inplace:
        ro = [freqs_cis]
        if q_scale is not None:
            ro.append(q_scale)
        if ks is not None and ks is not q_scale:
            ro.append(ks)
        _check_inplace(q, k, readonly=tuple(ro))

    def _fb():
        _record(name, "fallback", q.shape)
        if split:
            return _orig[name](q, k, freqs_cis, q_scale, k_scale, epsilon=epsilon, rot_dim=rot_dim)
        return _orig[name](q, k, freqs_cis, q_scale, k_scale, epsilon=epsilon)

    if (q.device.type != "mps" or k.device != q.device or freqs_cis.device != q.device
            or training(q, k, q_scale, ks) or q.dtype not in _MSL_T or k.dtype != q.dtype
            or q.numel() == 0 or k.numel() == 0 or q.dim() != 4 or k.dim() != 4
            or q.shape[0] != k.shape[0] or q.shape[3] != k.shape[3]
            or (inplace and (q.stride(-1) != 1 or k.stride(-1) != 1))):
        return _fb()
    try:
        layout = _detect_rms_rope_layout(q, freqs_cis, rot_dim)
        if layout is None:
            return _fb()
        bnhd, half, fr, fbs, fls, fsuf = layout
        D = int(q.shape[3])
        E = D // 32
        if split and (half % E != 0):
            return _fb()
        # Require same sequence length L between q and k for paired QK launch; else fall back.
        L_dim = 1 if bnhd else 2
        if q.shape[L_dim] != k.shape[L_dim]:
            return _fb()
        qp = _prep_rms_scale(q_scale, q, D)
        kp = _prep_rms_scale(ks, k, D)
        if qp is None or kp is None:
            return _fb()
        qw, has_qw = qp
        kw, has_kw = kp
        if q.stride(-1) != 1:
            q = q.contiguous()
        if k.stride(-1) != 1:
            k = k.contiguous()
        oq = q if inplace else torch.empty(q.shape, device=q.device, dtype=q.dtype)
        ok = k if inplace else torch.empty(k.shape, device=k.device, dtype=k.dtype)
        B = int(q.shape[0])
        if bnhd:
            L, Hq, Hk = int(q.shape[1]), int(q.shape[2]), int(k.shape[2])
            qsb, qsl, qsh = q.stride()[:3]
            ksb, ksl, ksh = k.stride()[:3]
            oqsb, oqsl, oqsh = oq.stride()[:3]
            oksb, oksl, oksh = ok.stride()[:3]
        else:
            Hq, Hk, L = int(q.shape[1]), int(k.shape[1]), int(q.shape[2])
            qsb, qsh, qsl = q.stride()[:3]
            ksb, ksh, ksl = k.stride()[:3]
            oqsb, oqsh, oqsl = oq.stride()[:3]
            oksb, oksh, oksl = ok.stride()[:3]
        total_rows = B * (Hq + Hk) * L
        ntg = (total_rows + _SG_PER_TG - 1) // _SG_PER_TG
        ny = min(ntg, _NY)
        nz = (ntg + ny - 1) // ny
        meta = [B, Hq, Hk, L, D, half,
                int(qsb), int(qsh), int(qsl), int(ksb), int(ksh), int(ksl),
                int(oqsb), int(oqsh), int(oqsl), int(oksb), int(oksh), int(oksl),
                int(fbs), int(fls), int(ny), int(split), int(has_qw), int(has_kw)]
        getattr(_get_lib(q.dtype), f"rms_rope_qk_{fsuf}")(
            q, k, oq, ok, fr, qw, kw, meta, float(epsilon),
            threads=(_TG, ny, nz), group_size=(_TG, 1, 1))
        _record(name, "kernel", q.shape)
        return oq, ok
    except Exception as e:
        if not _warned:
            print(f"{TAG} rms_rope QK kernel error ({e}); falling back to eager.", flush=True)
            _warned = True
        return _fb()


def rms_rope1_fused(x, freqs_cis, scale, epsilon=1e-6):
    return _rms_rope1_fused("rms_rope1", x, freqs_cis, scale, epsilon=epsilon, split=0, inplace=False)


def rms_rope1_inplace_fused(x, freqs_cis, scale, epsilon=1e-6):
    return _rms_rope1_fused("rms_rope1_", x, freqs_cis, scale, epsilon=epsilon, split=0, inplace=True)


def rms_rope_fused(q, k, freqs_cis, q_scale, k_scale=None, epsilon=1e-6):
    return _rms_rope_pair_fused("rms_rope", q, k, freqs_cis, q_scale, k_scale,
                                epsilon=epsilon, split=0, inplace=False)


def rms_rope_inplace_fused(q, k, freqs_cis, q_scale, k_scale=None, epsilon=1e-6):
    return _rms_rope_pair_fused("rms_rope_", q, k, freqs_cis, q_scale, k_scale,
                                epsilon=epsilon, split=0, inplace=True)


def rms_rope_split_half1_fused(x, freqs_cis, scale, epsilon=1e-6):
    return _rms_rope1_fused("rms_rope_split_half1", x, freqs_cis, scale,
                            epsilon=epsilon, split=1, inplace=False)


def rms_rope_split_half1_inplace_fused(x, freqs_cis, scale, epsilon=1e-6):
    return _rms_rope1_fused("rms_rope_split_half1_", x, freqs_cis, scale,
                            epsilon=epsilon, split=1, inplace=True)


def rms_rope_split_half_fused(q, k, freqs_cis, q_scale, k_scale=None, epsilon=1e-6, rot_dim=0):
    return _rms_rope_pair_fused("rms_rope_split_half", q, k, freqs_cis, q_scale, k_scale,
                                epsilon=epsilon, split=1, inplace=False, rot_dim=rot_dim)


def rms_rope_split_half_inplace_fused(q, k, freqs_cis, q_scale, k_scale=None, epsilon=1e-6, rot_dim=0):
    return _rms_rope_pair_fused("rms_rope_split_half_", q, k, freqs_cis, q_scale, k_scale,
                                epsilon=epsilon, split=1, inplace=True, rot_dim=rot_dim)


_PATCH_MAP = {
    "apply_rope1": "apply_rope1_fused",
    "apply_rope": "apply_rope_fused_pair",
    "apply_rope_split_half1": "apply_rope_split_half1_fused",
    "apply_rope_split_half": "apply_rope_split_half_fused_pair",
    "apply_rope1_": "apply_rope1_inplace_fused",
    "apply_rope_": "apply_rope_inplace_fused_pair",
    "apply_rope_split_half1_": "apply_rope_split_half1_inplace_fused",
    "apply_rope_split_half_": "apply_rope_split_half_inplace_fused_pair",
    "rms_rope1": "rms_rope1_fused",
    "rms_rope1_": "rms_rope1_inplace_fused",
    "rms_rope": "rms_rope_fused",
    "rms_rope_": "rms_rope_inplace_fused",
    "rms_rope_split_half1": "rms_rope_split_half1_fused",
    "rms_rope_split_half1_": "rms_rope_split_half1_inplace_fused",
    "rms_rope_split_half": "rms_rope_split_half_fused",
    "rms_rope_split_half_": "rms_rope_split_half_inplace_fused",
}
_installed = False


def _targets():
    """The modules whose attrs we patch: the eager package the registry reads, and the
    eager.rope source module, for direct importers."""
    import comfy_kitchen.backends.eager as e
    import comfy_kitchen.backends.eager.rope as r
    return (e, r)


def _do_install():
    global _installed
    if _installed:
        return True
    e, r = _targets()
    g = globals()
    for name, repl in _PATCH_MAP.items():
        if not hasattr(e, name):
            continue
        _orig[name] = getattr(e, name)
        setattr(e, name, g[repl])             # the attr the registry reads via getattr
        try:
            if hasattr(r, name):
                setattr(r, name, g[repl])     # source-module global
        except Exception:
            pass
    _installed = True
    return True


def install():
    from . import _caps
    if not _caps.resolve("ASFP8_ROPE_FAST", default_on=True, cap=_caps.has_compile_shader):
        return
    mps = getattr(torch.backends, "mps", None)
    if mps is None or not mps.is_available() or not hasattr(torch.mps, "compile_shader"):
        return
    have_ck = True
    try:
        import comfy_kitchen.backends.eager  # noqa: F401
    except ModuleNotFoundError as e:
        have_ck = False
        if e.name == "comfy_kitchen":
            print(f"{TAG} comfy_kitchen not installed; eager-rope retarget off.",
                  flush=True)
        else:
            # naming the missing submodule saves people reinstalling the wrong thing
            print(f"{TAG} comfy_kitchen is installed but {e.name} is missing; "
                  f"eager-rope retarget off.", flush=True)
    except Exception as e:
        # unimportable is not absent, and saying "not installed" misdirects people
        have_ck = False
        print(f"{TAG} comfy_kitchen present but failed to import ({e!r}); "
              f"eager-rope retarget off.", flush=True)
    if not have_ck:
        return
    try:
        _do_install()
    except Exception as e:                 # never fatal
        print(f"{TAG} eager install failed ({e}); leaving eager rope untouched.", flush=True)
        return
    print(f"{TAG} fused RoPE & RMSNorm+RoPE active on MPS ({len(_orig)} comfy_kitchen ops rerouted; "
          f"interleaved + split-half, out-of-place + in-place, strided + QK-fused; fp32 math).", flush=True)


def install_for_test():
    _do_install()


def uninstall_for_test():
    global _installed
    if not _installed:
        return
    e, r = _targets()
    for name, fn in _orig.items():
        setattr(e, name, fn)
        try:
            if hasattr(r, name):
                setattr(r, name, fn)
        except Exception:
            pass
    _orig.clear()
    _installed = False
