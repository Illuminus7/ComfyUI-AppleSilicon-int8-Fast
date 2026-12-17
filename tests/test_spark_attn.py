"""Spark-Attn (``sol_attn(key_order_from=...)``) on MPS: the per-row-tail kernel against a
reference, and comfy_kitchen's CUDA Spark tests (test_sol_attn.py) ported to the MPS path."""
import importlib

import pytest
import torch

from conftest import requires_mps

pytestmark = requires_mps


@pytest.fixture(scope="module")
def S():
    pytest.importorskip("comfy_kitchen.backends.eager.sol_attn")
    from _patches import sol_attn_mps as S
    assert S._verify() and S._verify_spark()
    return S


def _rel(a, b):
    a, b = a.float().cpu(), b.float().cpu()
    return ((a - b).norm() / b.norm()).item()


def _dense(q, k, v):
    return torch.nn.functional.scaled_dot_product_attention(*(x.float().transpose(1, 2) for x in (q, k, v))).transpose(1, 2)


def _ref_row_tail(q, k, v, sink_blocks=None, sink_q=None, topk_ratio=0.0, tau=1.0):
    """comfy_kitchen's eager sol_attn with the pooled tail scored per query row (its kernel tail 2)."""
    E = importlib.import_module("comfy_kitchen.backends.eager.sol_attn")
    b, t, h, d = q.shape
    n = (t + 63) // 64
    log2s = d ** -0.5 * E._LOG2E
    fq, fk, fv = q.float(), k.float(), v.float()
    lengths = E._block_lengths(t, n, q.device)
    kc, vc = E._pool(fk, n, "mean", lengths), E._pool(fv, n, "sum", lengths)
    k_mean = kc.mean(1, keepdim=True)
    kcc = kc - k_mean
    centroid = E._pool(fq, n, "mean", lengths)
    qh, kh, vh = fq.permute(0, 2, 1, 3), (fk - k_mean).permute(0, 2, 1, 3), fv.permute(0, 2, 1, 3)
    kch, vch = kcc.permute(0, 2, 1, 3), vc.permute(0, 2, 1, 3)
    s_tok = qh @ kh.transpose(-1, -2) * log2s
    s_row = qh @ kch.transpose(-1, -2) * log2s
    qblk = torch.arange(t) // 64
    colmean = torch.zeros(b, h, n, n).scatter_add_(2, qblk.view(1, 1, t, 1).expand(b, h, t, n), s_row)
    colmean = colmean / lengths.view(1, 1, n, 1)
    s0, s1 = sink_blocks or [0, 0]
    q0, q1 = sink_q or [0, 0]
    idx = torch.arange(n)
    if topk_ratio:
        ranked = colmean.clone()
        ranked[..., s0:s1] = float("-inf")
        kk = E._topk_count(n - E._sink_count(n, s0, s1), topk_ratio)
        exact = ranked >= ranked.topk(kk, -1).values[..., -1:]
    else:
        var = (centroid.pow(2) * kcc.pow(2).mean(1).unsqueeze(1)).sum(-1)
        exact = colmean > (tau * torch.sqrt(var * log2s * log2s + 1e-6)).permute(0, 2, 1).unsqueeze(-1)
    exact |= (idx.view(1, -1) - idx.view(-1, 1)).abs() <= 1
    exact |= ((idx >= s0) & (idx < s1)).view(1, 1, 1, n)
    exact |= ((idx >= q0) & (idx < q1)).view(1, 1, n, 1)
    ex_tok = exact.gather(2, qblk.view(1, 1, t, 1).expand(b, h, t, n))
    neg = torch.finfo(torch.float32).min
    logits = torch.cat([s_tok.masked_fill(~ex_tok.repeat_interleave(64, -1)[..., :t], neg),
                        s_row.masked_fill(ex_tok, neg)], -1)
    p = torch.exp2(logits - logits.amax(-1, keepdim=True)).masked_fill(logits <= neg, 0)
    num = p[..., :t] @ vh + p[..., t:] @ vch
    den = p[..., :t].sum(-1) + (p[..., t:] * lengths).sum(-1)
    return (num / den.unsqueeze(-1)).permute(0, 2, 1, 3)


def _clustered(t, h, clusters, noise, gen, d=128):
    """ck's _clustered_keys: rows shuffled over key clusters; queries point at their own cluster."""
    centres = torch.nn.functional.normalize(torch.randn(h, clusters, d, generator=gen), dim=-1)
    member = torch.stack([torch.randperm(t, generator=gen) % clusters for _ in range(h)])
    base = torch.gather(centres, 1, member.unsqueeze(-1).expand(-1, -1, d)).transpose(0, 1)
    k = base * 6 + noise * torch.randn(t, h, d, generator=gen)
    q = base * 6 + noise * torch.randn(t, h, d, generator=gen)
    v = base + 0.1 * torch.randn(t, h, d, generator=gen)
    return tuple(x.unsqueeze(0).bfloat16().to("mps") for x in (q, k, v)), member


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("T,kw", [(700, dict(tau=0.7, sink_blocks=[0, 2], sink_q=[1, 3])),
                                  (64 * 40 + 37, dict(topk_ratio=0.1, sink_blocks=[0, 1])),
                                  (450, dict(topk_ratio=0.3))])
def test_row_tail_kernel_matches_reference(S, T, kw, dtype):
    g = torch.Generator().manual_seed(T)
    q, k, v = (torch.randn(1, 3, T, 128, generator=g).to(dtype).transpose(1, 2) for _ in range(3))
    ref = _ref_row_tail(q, k, v, **kw)
    got = S._sol_attn_mps(q.to("mps"), k.to("mps"), v.to("mps"), kw.get("tau", 1.0), None, kw.get("sink_blocks"),
                          kw.get("sink_q"), kw.get("topk_ratio", 0.0), True, row_tail=True)
    assert _rel(got, ref) < 0.01


def test_row_tail_is_lossless_on_block_constant_keys(S):
    """ck test_order_tail_is_per_row: summaries of block-constant keys are exact, so 10% top-k
    with the per-row tail matches dense; without the tail (or with the per-block one) it doesn't."""
    g = torch.Generator().manual_seed(21)
    blocks, h = 40, 2
    t = 64 * blocks
    k, v = (torch.randn(1, blocks, 1, h, 128, generator=g).expand(1, blocks, 64, h, 128).reshape(1, t, h, 128)
            .bfloat16().to("mps") for _ in range(2))
    q = torch.randn(1, t, h, 128, generator=g).bfloat16().to("mps")
    dense = _dense(q, k, v)
    per_row = _rel(S._sol_attn_mps(q, k, v, 1.0, None, None, None, 0.1, True, row_tail=True), dense)
    no_tail = _rel(S._sol_attn_mps(q, k, v, 1.0, None, None, None, 0.1, False, row_tail=True), dense)
    per_block = _rel(S._sol_attn_mps(q, k, v, 1.0, None, None, None, 0.1, True), dense)
    assert per_row < 0.05 and no_tail > 3 * per_row and per_block > 3 * per_row


def test_key_order_groups_similar_keys(S):
    """ck test_key_order_groups_similar_keys: a reproducible per-head permutation that keeps the
    prefix and packs each key cluster into the same blocks."""
    g = torch.Generator().manual_seed(11)
    t, h, start = 64 * 70 + 30, 3, 128
    (q, k, _), member = _clustered(t, h, 32, 0.5, g)
    order = S._key_order(q, k, start).cpu()
    assert tuple(order.shape) == (1, h, t)
    assert torch.equal(order.sort(-1).values, torch.arange(t).expand(1, h, t))
    assert torch.equal(order[..., :start], torch.arange(start).expand(1, h, start))
    assert torch.equal(order, S._key_order(q, k, start).cpu())
    full = (t - start) // 64 * 64
    lab = torch.gather(member, 1, order[0, :, start:start + full]).view(h, -1, 64)
    purity = (lab.unsqueeze(-1) == lab.mode(-1).values[..., None, None]).float().mean().item()
    raster = member[:, start:start + full].view(h, -1, 64)
    raster_purity = (raster.unsqueeze(-1) == raster.mode(-1).values[..., None, None]).float().mean().item()
    assert purity > 0.6 and raster_purity < 0.2, (purity, raster_purity)


def test_public_key_order_from_is_gather_attend_scatter_and_beats_raster(S, monkeypatch):
    """sol_attn(key_order_from=) = permute -> per-row-tail Sol -> permute back, and on clustered
    keys in shuffled rows it is far closer to dense than top-k over raster blocks
    (ck test_key_order_lowers_topk_error)."""
    monkeypatch.setitem(S._orig, "sol_attn", lambda *a, **kw: pytest.fail("fell back to comfy_kitchen"))
    g = torch.Generator().manual_seed(12)
    (q, k, v), _ = _clustered(64 * 70, 3, 32, 0.5, g)
    kw = dict(topk_ratio=0.1, sink_blocks=[0, 1], sink_q=[0, 1])
    got = S.sol_attn(q, k, v, key_order_from=64, **kw)
    order = S._key_order(q, k, 64)
    idx = order.permute(0, 2, 1).unsqueeze(-1).expand(*q.shape)
    og = S._sol_attn_mps(*(x.gather(1, idx) for x in (q, k, v)), 1.0, None, [0, 1], [0, 1], 0.1, True, row_tail=True)
    assert torch.equal(got, torch.empty_like(og).scatter_(1, idx, og))
    dense = _dense(q, k, v)
    assert _rel(got, dense) < 0.5 * _rel(S.sol_attn(q, k, v, **kw), dense)


def test_key_order_from_falls_back_when_unsupported(S, monkeypatch):
    """token_aug or an unaligned start go to comfy_kitchen (which raises as before); a failed
    Spark self-check runs exact attention rather than erroring."""
    import _patches._caps as caps
    calls = []
    monkeypatch.setitem(S._orig, "sol_attn", lambda *a, **kw: (calls.append(kw.get("key_order_from")), "orig")[1])
    q = torch.randn(1, 640, 2, 128, device="mps", dtype=torch.bfloat16)
    assert S.sol_attn(q, q, q, topk_ratio=0.2, key_order_from=100) == "orig"
    assert S.sol_attn(q, q, q, topk_ratio=0.2, key_order_from=0, token_aug=64) == "orig"
    assert calls == [100, 0]
    monkeypatch.setitem(caps._kernel_ready, "spark_attn", False)
    out = S.sol_attn(q, q, q, topk_ratio=0.2, key_order_from=0)
    assert _rel(out, _dense(q, q, q)) < 0.01
