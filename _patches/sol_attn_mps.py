"""Patch: Sol-Attn block-sparse attention (ComfyUI's "Model Sparse Attention" node) on MPS.

comfy_kitchen ships Sol-Attn for CUDA/HIP only, and the node keeps every non-CUDA call
dense. This runs comfy_kitchen's eager reference algorithm (tau or top-k routing, sinks,
pooled tail) with shaders: one pass pools each 64-token block, the routing and the pooled
tail of every query block come from small block-level tensor ops, and a flash kernel
starts each query tile's online softmax from that pooled state and visits only the key
blocks routed exact. MiniMax H3 takes the node's generic attention-override path here
(its chunked qkv producer is CUDA-only). Spark-Attn (the node's spark-attn method,
``key_order_from``), CUDA-only in comfy_kitchen, runs here too: each head's rows are regrouped
so blocks hold similar keys (GPU-only PCA splits), a permute shader reorders q/k/v, the same
flash kernel runs with the tail scored per query row, and the rows go back. DEFAULT ON where
the shaders build and pass their self-check; ASFP8_SOL_ATTN=off disables.
"""

import sys

import torch

TAG = "[AppleSilicon-int8-Fast/sol_attn]"

_installed = False
_lib = None
_orig = {}
BLOCK = 64
_LOG2E = 1.4426950408889634

_MSL = r"""
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr int BQ = 32, BKV = 64, NSG = 4, D = 128, BLOCK = 64;
constant constexpr int TPR = NSG * 32 / BQ, CPT = BKV / TPR;
constant constexpr int OCAP = BQ * D / (NSG * 32);

// P = {T, H, n, q strides (b, t, h), k strides, v strides, summary tiles}; q/k/v [B, T, H, 128]
// per (b, h, 64-block): centroid (mean q), kc (mean k), vc (sum v), fp32 [B*H, n, D]
template <typename T>
inline void pool(const device T* Q, const device T* K, const device T* V, device float* qc, device float* kc,
                 device float* vc, constant long* P, uint g, uint lane) {
  const int Tn = P[0], H = P[1], n = P[2];
  const int j = g % n, h = (g / n) % H, b = g / (n * H);
  const int r0 = j * BLOCK, r1 = min(Tn, r0 + BLOCK);
  float4 sq = 0.0f, sk = 0.0f, sv = 0.0f;
  const long qb = long(b) * P[3] + long(h) * P[5] + lane * 4;
  const long kb = long(b) * P[6] + long(h) * P[8] + lane * 4;
  const long vb = long(b) * P[9] + long(h) * P[11] + lane * 4;
  for (int r = r0; r < r1; ++r) {
    sq += float4(*(const device vec<T, 4>*)(Q + qb + long(r) * P[4]));
    sk += float4(*(const device vec<T, 4>*)(K + kb + long(r) * P[7]));
    sv += float4(*(const device vec<T, 4>*)(V + vb + long(r) * P[10]));
  }
  const ulong o = (ulong(b * H + h) * n + j) * D + lane * 4;
  const float inv = 1.0f / float(r1 - r0);
  *(device float4*)(qc + o) = sq * inv;
  *(device float4*)(kc + o) = sk * inv;
  *(device float4*)(vc + o) = sv;
}

// One BQ-row query tile (inside one 64-row Sol-Attn query block). Stages Q into Qs, caches Oc's
// row map once, and uses lazy-max (+8 log2 headroom) to skip Oc rescaling on most exact blocks.
template <typename T>
inline void sattn(device T* Q, device T* K, device T* V, device T* O, constant long* P,
                  const device uchar* mask, const device float* kmean, const device float* pm,
                  const device float* pl, const device float* po, float scale,
                  device T* KS, device T* VS, const device float* lb,
                  uint3 tgid, uint tid, threadgroup float* Ss, threadgroup half* Ps,
                  threadgroup T* Qs, threadgroup float* rowbuf, threadgroup uint* rescale) {
  const int Tn = P[0], H = P[1], n = P[2], nsum = int(P[12]);
  const int b = tgid.z, tiles = (Tn + BQ - 1) / BQ, h = int(tgid.x) / tiles, q0 = int(tgid.x) % tiles * BQ;
  const int qr = min(BQ, Tn - q0), qb = q0 / BLOCK, bh = b * H + h;
  device T* Qp = Q + long(b) * P[3] + long(q0) * P[4] + long(h) * P[5];
  device T* Kp = K + long(b) * P[6] + long(h) * P[8];
  device T* Vp = V + long(b) * P[9] + long(h) * P[11];
  const long qsl = P[4], ksl = P[7], vsl = P[10];
  const device uchar* mrow = mask + (long(bh) * n + qb) * n;
  const long pr_ = long(bh) * n + qb;

  // Stage Q tile into threadgroup memory once (read on every exact key block instead of DRAM).
  for (uint i = tid; i < (BQ * D) / 4; i += NSG * 32) {
    const int r = int(i / (D / 4)), c = int(i % (D / 4)) * 4;
    *(threadgroup vec<T, 4>*)(Qs + r * D + c) = (r < qr) ? *(const device vec<T, 4>*)(Qp + long(r) * qsl + c) : vec<T, 4>(0);
  }
  if (tid == 0) { rescale[0] = 0; rescale[1] = 0; }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto dqk = matmul2d_descriptor(BQ, BKV, D, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<dqk, execution_simdgroups<NSG>> qk;
  constexpr auto dpv = matmul2d_descriptor(BQ, D, BKV, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<dpv, execution_simdgroups<NSG>> pv;

  auto tQ = tensor<threadgroup T, dextents<int32_t, 2>, tensor_inline>(Qs, dextents<int32_t, 2>(D, BQ)).template slice<D, BQ>(0, 0);
  auto tS = tensor(Ss, dextents<int, 2>{BKV, BQ}, array<int, 2>{1, BKV});
  auto tP0 = tensor(Ps, dextents<int, 2>{BKV, BQ}, array<int, 2>{1, BKV});
  auto tV0 = tensor(Vp, dextents<int, 2>{D, BKV}, array<int, 2>{1, int(vsl)});
  using PT = __tensor_ops_detail::__remove_addrspace_t<decltype(tP0)>;
  using VT = __tensor_ops_detail::__remove_addrspace_t<decltype(tV0)>;
  auto Oc = pv.get_destination_cooperative_tensor<PT, VT, float>();
  ushort orow[OCAP];
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < OCAP; ++i) {
    auto idx = Oc.get_multidimensional_index(i);
    orow[i] = idx[1];
    Oc[i] = po[pr_ * D + idx[0]];
  }

  const int row = tid / TPR, c0 = (tid % TPR) * CPT;
  // q.kmean for this row from staged Qs: TPR threads x 32 dims, combined over the row's lanes
  float qkm = 0.0f;
  if (row < qr) {
    const threadgroup T* qrow = Qs + row * D + (tid % TPR) * (D / TPR);
    const device float* km = kmean + long(bh) * D + (tid % TPR) * (D / TPR);
    for (int d = 0; d < D / TPR; d += 4) qkm += dot(float4(*(const threadgroup vec<T, 4>*)(qrow + d)), *(const device float4*)(km + d));
  }
  for (int o = 1; o < TPR; o <<= 1) qkm += simd_shuffle_xor(qkm, ushort(o));
  float m = pm[pr_], l = pl[pr_];
  const float sl2 = scale * M_LOG2E_F;
  int it = 0;
  // Per-row tail (Spark): the first nsum iterations attend each row to the block summary keys
  // KS (centred mean keys) with values VS (mean values) and log2(block length) as a bias, skipping
  // the blocks this query block routes exact; then the exact blocks as usual.
  device T* KSb = KS + long(bh) * n * D;
  device T* VSb = VS + long(bh) * n * D;
  for (int i = 0; i < nsum + n; ++i) {
    const bool summ = i < nsum;
    int kr, st = 0;
    device T* Kt;
    device T* Vt;
    long kst, vst;
    if (summ) {
      st = i * BKV;
      kr = min(BKV, n - st);
      bool any = false;
      for (int j = 0; j < kr; ++j) any = any || !mrow[st + j];
      if (!any) continue;
      Kt = KSb + long(st) * D; Vt = VSb + long(st) * D; kst = D; vst = D;
    } else {
      const int kb = i - nsum;
      if (!mrow[kb]) continue;   // uniform over the tile: all its rows share one query block
      const int k0 = kb * BLOCK;
      kr = min(BKV, Tn - k0);
      Kt = Kp + long(k0) * ksl; Vt = Vp + long(k0) * vsl; kst = ksl; vst = vsl;
    }
    auto tK = tensor(Kt, dextents<int, 2>{D, kr}, array<int, 2>{1, int(kst)});
    qk.run(tQ, tK, tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) rescale[(it + 1) & 1] = 0;
    const threadgroup float4* sr = (const threadgroup float4*)(Ss + row * BKV + c0);
    float sv[CPT];
    for (int j = 0; j < CPT / 4; ++j) {
      const float4 t = sr[j];
      sv[4 * j] = t.x; sv[4 * j + 1] = t.y; sv[4 * j + 2] = t.z; sv[4 * j + 3] = t.w;
    }
    float bm = -FLT_MAX;
    bool live[CPT];
    for (int j = 0; j < CPT; ++j) {
      const int c = c0 + j;
      live[j] = c < kr && (!summ || !mrow[st + c]);
      sv[j] = live[j] ? (summ ? sv[j] * sl2 + lb[st + c] : (sv[j] - qkm) * sl2) : -FLT_MAX;
      bm = max(bm, sv[j]);
    }
    for (int o = 1; o < TPR; o <<= 1) bm = max(bm, simd_shuffle_xor(bm, ushort(o)));
    const bool moved = bm > m + 8.0f;
    const float mn = moved ? bm : m;
    const float alpha = moved ? fast::exp2(m - mn) : 1.0f;
    m = mn;
    float bs = 0.0f;
    threadgroup half4* pw = (threadgroup half4*)(Ps + row * BKV + c0);
    if (kr < BKV || summ) {
      for (int j = 0; j < CPT / 4; ++j) {
        const bool4 mc = bool4(live[4 * j], live[4 * j + 1], live[4 * j + 2], live[4 * j + 3]);
        const float4 p = select(float4(0.0f),
                                float4(fast::exp2(sv[4 * j] - mn), fast::exp2(sv[4 * j + 1] - mn),
                                       fast::exp2(sv[4 * j + 2] - mn), fast::exp2(sv[4 * j + 3] - mn)),
                                mc);
        bs += p.x + p.y + p.z + p.w;
        pw[j] = half4(p);
      }
    } else {
      for (int j = 0; j < CPT / 4; ++j) {
        const float4 p = float4(fast::exp2(sv[4 * j] - mn), fast::exp2(sv[4 * j + 1] - mn),
                                fast::exp2(sv[4 * j + 2] - mn), fast::exp2(sv[4 * j + 3] - mn));
        bs += p.x + p.y + p.z + p.w;
        pw[j] = half4(p);
      }
    }
    for (int o = 1; o < TPR; o <<= 1) bs += simd_shuffle_xor(bs, ushort(o));
    l = l * alpha + bs;
    if (tid % TPR == 0) {
      rowbuf[row] = alpha;
      if (moved) rescale[it & 1] = 1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (rescale[it & 1]) {
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < OCAP; ++i) Oc[i] *= rowbuf[orow[i]];
    }
    auto tP = tensor(Ps, dextents<int, 2>{kr, BQ}, array<int, 2>{1, BKV});
    auto tV = tensor(Vt, dextents<int, 2>{D, kr}, array<int, 2>{1, int(vst)});
    pv.run(tP, tV, Oc);
    ++it;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid % TPR == 0) rowbuf[row] = 1.0f / max(l, 1e-30f);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device T* Op = O + (long(b) * Tn + q0) * H * D + h * D;
  for (uint16_t i = 0; i < Oc.get_capacity(); ++i) {
    if (!Oc.is_valid_element(i)) continue;
    auto idx = Oc.get_multidimensional_index(i);
    if (idx[1] < qr) Op[long(idx[1]) * H * D + idx[0]] = T(Oc[i] * rowbuf[idx[1]]);
  }
}

#define KERNELS(S, T) \
kernel void pool_##S(const device T* Q [[buffer(0)]], const device T* K [[buffer(1)]], const device T* V [[buffer(2)]], \
                     device float* qc [[buffer(3)]], device float* kc [[buffer(4)]], device float* vc [[buffer(5)]], \
                     constant long* P [[buffer(6)]], uint t [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { \
  pool<T>(Q, K, V, qc, kc, vc, P, t / 32, lane); \
} \
kernel void sattn_##S(device T* Q [[buffer(0)]], device T* K [[buffer(1)]], device T* V [[buffer(2)]], device T* O [[buffer(3)]], \
                      constant long* P [[buffer(4)]], const device uchar* mask [[buffer(5)]], const device float* kmean [[buffer(6)]], \
                      const device float* pm [[buffer(7)]], const device float* pl [[buffer(8)]], const device float* po [[buffer(9)]], \
                      constant float& scale [[buffer(10)]], device T* KS [[buffer(11)]], device T* VS [[buffer(12)]], \
                      const device float* lb [[buffer(13)]], uint3 tgid [[threadgroup_position_in_grid]], \
                      uint tid [[thread_index_in_threadgroup]]) { \
  threadgroup float Ss[BQ * BKV]; \
  threadgroup half Ps[BQ * BKV]; \
  threadgroup T Qs[BQ * D]; \
  threadgroup float rowbuf[BQ]; \
  threadgroup uint rescale[2]; \
  sattn<T>(Q, K, V, O, P, mask, kmean, pm, pl, po, scale, KS, VS, lb, tgid, tid, Ss, Ps, Qs, rowbuf, rescale); \
}
KERNELS(bf16, bfloat)
KERNELS(f16, half)

// Spark row order: per (b, h), row r of the regrouped sequence is row order[b, h, r] of the input.
// R = {T, H, src strides (b, t, h), dst strides (b, t, h), scatter}; one simdgroup per row, 4 lanes x 32.
template <typename T>
inline void permute_rows(const device T* src, device T* dst, const device long* order, constant long* R,
                         uint g, uint lane) {
  const long Tn = R[0], H = R[1];
  const long r = g % Tn, h = (g / Tn) % H, b = g / (Tn * H);
  const long o = order[(b * H + h) * Tn + r];
  const long rs = R[8] ? r : o, rd = R[8] ? o : r;
  *(device vec<T, 4>*)(dst + b * R[5] + rd * R[6] + h * R[7] + lane * 4) =
      *(const device vec<T, 4>*)(src + b * R[2] + rs * R[3] + h * R[4] + lane * 4);
}
#define PERMUTE(S, T) \
kernel void permute_##S(const device T* src [[buffer(0)]], device T* dst [[buffer(1)]], const device long* order [[buffer(2)]], \
                        constant long* R [[buffer(3)]], uint t [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { \
  permute_rows<T>(src, dst, order, R, t / 32, lane); \
}
PERMUTE(bf16, bfloat)
PERMUTE(f16, half)
"""

_SUFFIX = {torch.bfloat16: "bf16", torch.float16: "f16"}


def _route(qc, kc, vc, T, n, tau, log2s, sink_blocks, sink_q, topk_ratio, tail):
    """Block-level part of the reference: routing mask and the pooled tail of every query
    block. qc/kc/vc [BH, n, D] fp32 -> (mask uint8, kmean, pm, pl, po)."""
    dev = qc.device
    lengths = torch.full((n,), float(BLOCK), device=dev)
    if T - (n - 1) * BLOCK < BLOCK:
        lengths[-1] = float(T - (n - 1) * BLOCK)
    kmean = kc.mean(dim=1, keepdim=True)
    kcc = kc - kmean
    colmean = torch.bmm(qc, kcc.transpose(1, 2)) * log2s                    # [BH, nq, nk]
    s0, s1 = (sink_blocks or [0, 0])[:2]
    q0, q1 = (sink_q or [0, 0])[:2]
    idx = torch.arange(n, device=dev)
    if topk_ratio:
        ranked = colmean.clone()
        ranked[..., s0:s1] = float("-inf")
        n_sink = max(0, min(s1, n) - min(s0, n))
        kk = max(0, min(n - n_sink - 1, max(1, round(topk_ratio * (n - n_sink)))))
        exact = ranked >= ranked.topk(kk, dim=-1).values[..., -1:] if kk else torch.zeros_like(ranked, dtype=torch.bool)
    else:
        var = (qc.pow(2) * kcc.pow(2).mean(dim=1, keepdim=True)).sum(-1)    # [BH, nq]
        exact = colmean > (tau * torch.sqrt(var * log2s * log2s + 1e-6)).unsqueeze(-1)
    exact |= ((idx.view(1, -1) - idx.view(-1, 1)).abs() <= 1)
    exact |= ((idx >= s0) & (idx < s1)).view(1, 1, n)
    exact |= ((idx >= q0) & (idx < q1)).view(1, n, 1)
    if tail:
        logits = colmean.masked_fill(exact, float("-inf"))
        pm = logits.amax(dim=-1)
        p = torch.exp2(logits - pm.clamp_min(-1e30).unsqueeze(-1))
        pl = (p * lengths).sum(-1)
        po = torch.bmm(p, vc)
        pm = pm.clamp_min(-3.0e38)                                          # empty tail: -FLT_MAX, l = 0
    else:
        pm = torch.full(colmean.shape[:2], -3.0e38, device=dev)
        pl = torch.zeros_like(pm)
        po = torch.zeros(*colmean.shape[:2], qc.shape[-1], device=dev)
    return exact.to(torch.uint8).contiguous(), kmean.contiguous(), pm.contiguous(), pl.contiguous(), po.contiguous()


def _sol_attn_mps(q, k, v, tau, scale, sink_blocks, sink_q, topk_ratio, tail, row_tail=False):
    """row_tail: the pooled tail per query row rather than per query block (Spark-Attn's,
    comfy_kitchen's kernel tail 2): each row scores every left-out block's centred mean key."""
    B, T, H, D = q.shape
    n = (T + BLOCK - 1) // BLOCK
    scale = D ** -0.5 if scale is None else scale
    row_tail = bool(row_tail and tail)
    P = [T, H, n, q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2),
         v.stride(0), v.stride(1), v.stride(2), -(-n // BLOCK) if row_tail else 0]
    sfx = _SUFFIX[q.dtype]
    qc, kc, vc = (torch.empty(B * H, n, D, device=q.device) for _ in range(3))
    getattr(_lib, "pool_" + sfx)(q, k, v, qc, kc, vc, P, threads=(B * H * n * 32, 1, 1), group_size=(256, 1, 1))
    mask, kmean, pm, pl, po = _route(qc, kc, vc, T, n, tau, scale * _LOG2E, sink_blocks, sink_q, topk_ratio,
                                     tail and not row_tail)
    if row_tail:
        lengths = torch.full((n,), float(BLOCK), device=q.device)
        lengths[-1] = float(T - (n - 1) * BLOCK)
        ks = (kc - kmean).to(q.dtype).contiguous()
        vs = (vc / lengths.view(1, -1, 1)).to(q.dtype).contiguous()
        lb = torch.log2(lengths).contiguous()
    else:
        ks = vs = torch.empty(4, device=q.device, dtype=q.dtype)
        lb = torch.empty(4, device=q.device)
    out = torch.empty(B, T, H, D, device=q.device, dtype=q.dtype)
    getattr(_lib, "sattn_" + sfx)(q, k, v, out, P, mask, kmean, pm, pl, po, float(scale), ks, vs, lb,
                                  threads=(-(-T // 32) * H * 128, 1, B), group_size=(128, 1, 1))
    return out


# Spark-Attn key grouping (arXiv 2611.24256), after comfy_kitchen's CUDA sol_key_order: rows from
# `start` on are regrouped per head so each 64-row block holds similar keys. Features are the unit
# keys under the queries' covariance, in the keys' top principal subspace; rows are halved
# recursively along each node's principal direction. comfy_kitchen finishes the last levels in a
# CUDA kernel; here the halving simply runs down to 64-row leaves, with power iteration for the
# per-node directions so no level waits on the CPU.
_GROUP_DIMS = 16
_GROUP_DIRS = 3
_GROUP_SAMPLES = 1024
_BASIS_ROWS = 4096


def _feature_basis(qs, ks, r):
    """[BH, D, r]: Cholesky factor of the query sample's covariance times the top-r principal
    directions of the key sample's unit features. qs, ks [BH, rows, D] fp32."""
    d = qs.shape[-1]
    qs = qs - qs.mean(1, keepdim=True)
    m2 = torch.bmm(qs.transpose(1, 2), qs) / qs.shape[1]
    ridge = (1e-3 * m2.diagonal(dim1=1, dim2=2).mean(-1)).clamp_min(1e-12)
    m2 = m2 + ridge[:, None, None] * torch.eye(d, device=m2.device)
    chol = torch.linalg.cholesky_ex(m2)[0]
    xs = torch.bmm(ks, chol)
    xs = xs / xs.norm(2.0, -1, keepdim=True).clamp_min(1e-12)
    gram = torch.bmm(xs.transpose(1, 2), xs)
    return torch.bmm(chol, _top_subspace(gram, r))


def _top_subspace(gram, r, squarings=5, iters=3):
    """[BH, d, d] PSD -> [BH, d, r] orthonormal basis of its top-r eigenspace. eigh of a 128x128
    falls back to the CPU on MPS (~13 ms and a sync per call); subspace iteration on gram^32
    stays on the GPU in ~1 ms and agrees with eigh's subspace to ~0.99."""
    g = gram / gram.diagonal(dim1=1, dim2=2).sum(-1).clamp_min(1e-30)[:, None, None]
    for _ in range(squarings):
        g = torch.bmm(g, g)
        g = g / g.diagonal(dim1=1, dim2=2).sum(-1).clamp_min(1e-30)[:, None, None]
    d = gram.shape[-1]
    basis = torch.eye(d, device=gram.device)[:, :r] + torch.linspace(0.0, 0.5, d, device=gram.device)[:, None]
    basis = basis.expand(gram.shape[0], d, r)
    for _ in range(iters):
        basis = torch.linalg.qr(torch.bmm(g, basis))[0]
    return basis


def _split_directions(gram, nd):
    """[N, r, r] PSD -> [N, r, nd] its top-nd principal directions, roughly largest first (QR
    subspace iteration orders its columns by eigenvalue as it converges; an eigh to order them
    exactly would sync the GPU on every pass)."""
    return _top_subspace(gram, nd, squarings=3, iters=2)


def _group_rows(feat):
    """feat [BH, n, r] fp32 unit rows -> [BH, n] int64 row per position, every 64-run holding
    similar rows. Positions are padded to 64 * 2^L; padding (zero features) sorts last in every
    node, so the real rows stay a prefix and each split lands on a 64-row boundary. As in
    comfy_kitchen, one pass estimates a node's top _GROUP_DIRS directions and the next levels
    split on them in turn (the projections ride along as extra feature columns)."""
    bh, n, r = feat.shape
    dev = feat.device
    nb = (n + BLOCK - 1) // BLOCK
    levels = max(0, (nb - 1).bit_length())
    total = BLOCK << levels
    nd_max = min(_GROUP_DIRS, levels) if levels else 1
    xg = torch.cat([feat, feat.new_zeros(bh, n, nd_max)], -1)
    xg = torch.cat([xg, xg.new_zeros(bh, total - n, r + nd_max)], 1).view(-1, r + nd_max)
    perm = torch.arange(total, device=dev).clamp_(max=n).repeat(bh)               # [bh * total]
    pos = torch.arange(bh * total, device=dev)
    level = 0
    while level < levels:
        nd = min(nd_max, levels - level)
        w = total >> level
        x3 = xg.view(-1, w, r + nd_max)[..., :r]
        stride = max(1, w // _GROUP_SAMPLES)
        xs = x3[:, ::stride]
        cnt = (perm < n).view(-1, w)[:, ::stride].sum(1).clamp(min=1).float()[:, None, None]
        mean = xs.sum(1)
        gram = torch.bmm(xs.transpose(1, 2), xs) - mean[:, :, None] * mean[:, None, :] / cnt
        xg.view(-1, w, r + nd_max)[..., r:r + nd] = torch.bmm(x3, _split_directions(gram, nd))
        for j in range(nd):
            wj = w >> j
            score = xg[:, r + j].view(-1, wj).masked_fill((perm >= n).view(-1, wj), float("inf"))
            flat = (score.argsort(1) + pos.view(-1, wj)[:, :1]).view(-1)
            xg = xg.index_select(0, flat)
            perm = perm.index_select(0, flat)
        level += nd
    return perm.view(bh, total)[:, :n]


def _key_order(q, k, start):
    """int64 [B, H, T] row order: rows below start in place, the rest grouped per head.
    q, k [B, T, H, D] post-rope."""
    B, T, H, D = q.shape
    n, dev = T - start, q.device
    order = torch.arange(T, device=dev).expand(B * H, T).contiguous()
    if n <= BLOCK:
        return order.view(B, H, T)
    r = min(_GROUP_DIMS, D)
    step = max(1, n // _BASIS_ROWS)
    rows = lambda x, s: x[:, start::s].permute(0, 2, 1, 3).reshape(B * H, -1, D)   # noqa: E731
    w = _feature_basis(rows(q, step).float(), rows(k, step).float(), r)
    feat = torch.bmm(rows(k, 1), w.to(k.dtype)).float()
    feat = feat / feat.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    order[:, start:] = _group_rows(feat) + start
    return order.view(B, H, T)


def _permute(src, order, scatter=False):
    """[B, T, H, D] rows regrouped per head by order [B, H, T] (scatter: the inverse), into a
    contiguous tensor. torch's gather/scatter with a [B, T, H, D] index is ~10x slower on MPS."""
    B, T, H, D = src.shape
    dst = torch.empty(B, T, H, D, device=src.device, dtype=src.dtype)
    R = [T, H, *src.stride()[:3], *dst.stride()[:3], int(scatter)]
    getattr(_lib, "permute_" + _SUFFIX[src.dtype])(src, dst, order, R, threads=(B * H * T * 32, 1, 1),
                                                   group_size=(256, 1, 1))
    return dst


def _spark_attn_mps(q, k, v, tau, scale, sink_blocks, sink_q, topk_ratio, tail, key_order_from):
    """Regroup each head's rows in key order, Sol-Attn with the per-row tail, put them back."""
    order = _key_order(q, k, key_order_from).contiguous()
    qg, kg, vg = (_permute(x, order) for x in (q, k, v))
    og = _sol_attn_mps(qg, kg, vg, tau, scale, sink_blocks, sink_q, topk_ratio, tail, row_tail=True)
    del qg, kg, vg
    return _permute(og, order, scatter=True)


def _eligible(q, k, v, key_bias, block_len, coarse_gate, q_offset=0):
    return (q.device.type == "mps" and k.device == q.device and v.device == q.device
            and q.dim() == 4 and q.shape[-1] == 128 and q.numel() > 0 and q.dtype in _SUFFIX
            and k.shape == q.shape and v.shape == q.shape and k.dtype == q.dtype and v.dtype == q.dtype
            and q.stride(-1) == 1 and k.stride(-1) == 1 and v.stride(-1) == 1
            and q.storage_offset() % 4 == 0 and k.storage_offset() % 4 == 0 and v.storage_offset() % 4 == 0
            and all(st % 4 == 0 for st in (*q.stride()[:3], *k.stride()[:3], *v.stride()[:3]))
            and key_bias is None and block_len is None and coarse_gate is None and q_offset == 0)


def _key_order_ok(key_order_from, T, token_aug):
    return (key_order_from is None
            or (not token_aug and 0 <= key_order_from < T and key_order_from % BLOCK == 0))


def sol_attn(q, k, v, tau=1.0, scale=None, sink_blocks=None, sink_q=None, key_bias=None, topk_ratio=0.0,
             tail=True, block_len=None, coarse_gate=None, token_aug=0, q_offset=0, **kwargs):
    """comfy_kitchen.sol_attn on MPS (``token_aug`` is CUDA-only refinement; the reference ignores it too).
    ``key_order_from`` (Spark-Attn) regroups rows by key similarity and takes the per-row tail."""
    from . import _caps
    key_order_from = kwargs.pop("key_order_from", None)
    if (not kwargs and _eligible(q, k, v, key_bias, block_len, coarse_gate, q_offset)
            and _key_order_ok(key_order_from, q.shape[1], token_aug)
            and _caps.kernel_ready("sol_attn", _verify)):
        if key_order_from is None:
            return _sol_attn_mps(q, k, v, tau, scale, sink_blocks, sink_q, topk_ratio, tail)
        if _caps.kernel_ready("spark_attn", _verify_spark):
            return _spark_attn_mps(q, k, v, tau, scale, sink_blocks, sink_q, topk_ratio, tail, int(key_order_from))
        return _dense(q, k, v, scale)   # comfy_kitchen has no non-CUDA Spark; exact beats an error
    if key_order_from is not None:
        kwargs["key_order_from"] = key_order_from
    return _orig["sol_attn"](q, k, v, tau=tau, scale=scale, sink_blocks=sink_blocks, sink_q=sink_q,
                             key_bias=key_bias, topk_ratio=topk_ratio, tail=tail, block_len=block_len,
                             coarse_gate=coarse_gate, token_aug=token_aug, q_offset=q_offset, **kwargs)


def _verify():
    global _lib
    try:
        _lib = torch.mps.compile_shader(_MSL)
    except Exception as e:
        print(f"{TAG} shader did not compile; sparse attention stays dense: {e!r}")
        return False
    from comfy_kitchen.backends.eager.sol_attn import sol_attn as ref_sol_attn
    g = torch.Generator().manual_seed(0)
    errs = []
    # ragged length, sinks, both routing modes, a strided BHTD-transposed layout like the node passes
    for T, kw in ((700, dict(tau=0.7, sink_blocks=[0, 2], sink_q=[1, 3])),
                  (450, dict(topk_ratio=0.3, sink_blocks=[0, 1])),
                  (300, dict(tau=1.0, tail=False))):
        q, k, v = (torch.randn(1, 3, T, 128, generator=g).to(torch.bfloat16).transpose(1, 2) for _ in range(3))
        ref = ref_sol_attn(q.float(), k.float(), v.float(), **kw)
        got = _sol_attn_mps(q.to("mps"), k.to("mps"), v.to("mps"), kw.get("tau", 1.0), None, kw.get("sink_blocks"),
                            kw.get("sink_q"), kw.get("topk_ratio", 0.0), kw.get("tail", True)).cpu().float()
        errs.append(((got - ref).norm() / ref.norm()).item())
    if not max(errs) < 0.01:
        print(f"{TAG} self-check mismatch (rel errs {[f'{e:.3g}' for e in errs]}); sparse attention stays dense.")
        return False
    return True


def _dense(q, k, v, scale):
    o = torch.nn.functional.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                                         scale=scale)
    return o.transpose(1, 2).contiguous()


def _verify_spark():
    """Spark self-check: the order is a per-head permutation that keeps the prefix, and with keys
    and values constant inside each block the per-row tail is lossless, so 10% top-k matches dense
    (comfy_kitchen's test_order_tail_is_per_row)."""
    try:
        g = torch.Generator().manual_seed(21)
        q = torch.randn(1, 64 * 20 + 9, 2, 128, generator=g).to(torch.bfloat16).to("mps")
        order = _key_order(q, q, 64).cpu()
        T = q.shape[1]
        ok_order = (torch.equal(order.sort(-1).values, torch.arange(T).expand(1, 2, T))
                    and torch.equal(order[..., :64], torch.arange(64).expand(1, 2, 64)))
        blocks, h = 40, 2
        t = 64 * blocks
        k, v = (torch.randn(1, blocks, 1, h, 128, generator=g).expand(1, blocks, 64, h, 128).reshape(1, t, h, 128)
                .to(torch.bfloat16).to("mps") for _ in range(2))
        q = torch.randn(1, t, h, 128, generator=g).to(torch.bfloat16).to("mps")
        ref = _dense(q.float(), k.float(), v.float(), None)
        got = _spark_attn_mps(q, k, v, 1.0, None, None, None, 0.1, True, 0).float()
        err = ((got - ref).norm() / ref.norm()).item()
    except Exception as e:
        print(f"{TAG} Spark-Attn failed its self-check ({e!r}); Spark calls run dense.")
        return False
    if not (ok_order and err < 0.05):
        print(f"{TAG} Spark-Attn self-check mismatch (order ok {ok_order}, rel err {err:.3g}); Spark calls run dense.")
        return False
    return True


def _patch_node():
    """The node keeps non-CUDA calls dense in _ineligible(); accept MPS there. Its module
    is loaded by ComfyUI under a path-derived name, so find it by its contents."""
    for mod in list(sys.modules.values()):
        d = getattr(mod, "__dict__", None)
        if not isinstance(d, dict) or "make_attention_override" not in d:
            continue
        f = d.get("_ineligible")
        if f is None or getattr(f, "_asfp8", False):
            continue

        def _ineligible(q, k, v, dim_head, _orig_f=f):
            if q.device.type == "mps":
                if dim_head != 128:
                    return f"head_dim {dim_head} != 128"
                if q.shape != k.shape or q.shape != v.shape:
                    return "cross-attention or GQA (kept dense)"
                if q.dtype not in (torch.bfloat16, torch.float16) or k.dtype != q.dtype or v.dtype != q.dtype:
                    return f"dtypes {q.dtype}/{k.dtype}/{v.dtype}"
                return None
            return _orig_f(q, k, v, dim_head)

        _ineligible._asfp8 = True
        mod._ineligible = _ineligible


def install():
    global _installed
    if _installed or sys.platform != "darwin":
        return
    from . import _caps
    if not _caps.resolve("ASFP8_SOL_ATTN", default_on=True, cap=_caps.shader_gate):
        return
    try:
        import comfy_kitchen as ck
    except Exception:
        return
    if not hasattr(ck, "sol_attn"):
        return
    from ._common import rebind_everywhere
    _orig["sol_attn"] = ck.sol_attn
    ck.sol_attn = sol_attn
    rebind_everywhere(_orig["sol_attn"], sol_attn)
    _patch_node()
    from ._common import on_first_model_load
    on_first_model_load(_patch_node)
    _installed = True
    print(f"{TAG} Model Sparse Attention (Sol-Attn, Spark-Attn) runs on MPS shaders (self-check on first use).")
