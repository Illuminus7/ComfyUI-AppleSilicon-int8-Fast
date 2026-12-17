"""Tests for the bit-identical Krea2 speedups: the paired gate/up INT8 GEMM with its SwiGLU
epilogue, and the last block computing only the image rows the output keeps (block level and
through SingleStreamDiT._forward, with and without reference latents)."""
import importlib
import os
import sys
from types import SimpleNamespace

import pytest
import torch

from conftest import requires_mps

COMFY = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


@pytest.fixture(scope="module")
def K():
    if COMFY not in sys.path:
        sys.path.insert(0, COMFY)
    try:
        import comfy.options
        comfy.options.enable_args_parsing(False)
        km = importlib.import_module("comfy.ldm.krea2.model")
    except Exception as e:
        pytest.skip(f"ComfyUI not importable: {e!r}")
    from _patches import krea2_mps as K
    for c in (km.RMSNorm, km.SwiGLU, km.Attention, km.SingleStreamBlock, km.LastLayer):
        K._orig.setdefault(c.__name__, c.forward)
    K._orig.setdefault("SingleStreamDiT._forward", km.SingleStreamDiT._forward)
    if K._orig["SingleStreamBlock"] is K._block_forward:
        pytest.skip("patch already installed in this process")
    return K


class _Int8Linear(torch.nn.Module):
    """Stand-in for a direct-int8 MixedPrecisionOps Linear (per-row weight scale, no ConvRot)."""

    def __init__(self, lin):
        super().__init__()
        w = lin.weight.detach().float()
        scale = w.abs().amax(1, keepdim=True).clamp_min(1e-8) / 127
        self.weight = SimpleNamespace(_qdata=(w / scale).round().clamp(-127, 127).to(torch.int8).contiguous(),
                                      _params=SimpleNamespace(scale=scale.contiguous()))
        self.bias = None
        self.out_features = lin.out_features

    def forward(self, x):
        from _patches import int8_linear_kernel_mps as I
        assert x.shape[-1] % 256 == 0, "the int8 activation kernel needs K % 256 == 0"
        return I._int8_linear_kernel(x, self.weight._qdata, self.weight._params.scale, None, False)


@pytest.fixture
def fused(K, monkeypatch):
    """Route Krea2 modules through the fused forwards and treat _Int8Linear as direct int8;
    attention takes the pack's flash kernel, as it does with the node installed."""
    import comfy.ldm.krea2.model as km
    from _patches import attention_mps as A
    assert K._verify() and A._verify(128)
    for cls, fn in ((km.RMSNorm, K._rmsnorm_forward), (km.SwiGLU, K._swiglu_forward),
                    (km.Attention, K._attention_forward), (km.SingleStreamBlock, K._block_forward),
                    (km.LastLayer, K._last_forward)):
        monkeypatch.setattr(cls, "forward", fn)
    monkeypatch.setattr(K, "direct_int8_target", lambda x, lin: (lin.weight, False) if isinstance(lin, _Int8Linear) else None)
    monkeypatch.setattr(K, "quant_target", lambda x, *lins: False if any(isinstance(l, _Int8Linear) for l in lins) else None)
    monkeypatch.setattr(A, "_installed", True)
    return K


def _int8_block(blk):
    a, m = blk.attn, blk.mlp
    a.wq, a.wk, a.wv, a.gate, a.wo = (_Int8Linear(getattr(a, n)) for n in ("wq", "wk", "wv", "gate", "wo"))
    m.gate, m.up, m.down = (_Int8Linear(getattr(m, n)) for n in ("gate", "up", "down"))
    return blk


def _block(seed, int8=True, features=512, heads=4, kvheads=1):
    import comfy.ldm.krea2.model as km
    import comfy.ops
    torch.manual_seed(seed)
    # multiplier 3: MLP width 1024, a multiple of 256 like every real int8 projection input
    blk = km.SingleStreamBlock(features, heads, 3, False, kvheads, operations=comfy.ops.disable_weight_init)
    for p in blk.parameters():
        p.data.normal_(0, 0.05)
    blk = blk.to("mps", torch.bfloat16)
    return _int8_block(blk) if int8 else blk


def _freqs(B, L):
    from comfy.ldm.flux.layers import EmbedND
    return EmbedND(dim=128, theta=1000, axes_dim=[32, 48, 48])(torch.rand(B, L, 3, device="mps") * 10)


@requires_mps
@pytest.mark.parametrize("M,N,K_", [(512, 256, 512), (200, 200, 512), (317, 192, 256), (700, 320, 1024)])
@pytest.mark.parametrize("per_n", [True, False])
@pytest.mark.parametrize("bias", [False, True])
def test_paired_swiglu_is_bit_identical_to_two_gemms(M, N, K_, per_n, bias):
    """One kernel for gate and up, silu(gate) * up in its epilogue: exactly what two int8 GEMMs
    (each rounded to bf16) followed by silu * up produce, including the edge tiles."""
    from _patches import int8_linear_kernel_mps as I
    assert I._verify() and I._paired_swiglu_ready()
    g = torch.Generator().manual_seed(M + N)
    a8 = torch.randint(-127, 128, (M, K_), generator=g, dtype=torch.int8).to("mps")
    asc = (torch.rand(M, generator=g) * 0.01 + 0.001).to("mps")
    wg, wu = (torch.randint(-127, 128, (N, K_), generator=g, dtype=torch.int8).to("mps") for _ in range(2))
    wsg, wsu = ((torch.rand(N if per_n else 1, generator=g) * 1e-3 + 1e-4).to("mps") for _ in range(2))
    bg, bu = ((torch.randn(N, generator=g) * 0.1).to("mps", torch.bfloat16) if bias else None for _ in range(2))
    gate = I._int8_matmul(a8, asc, wg, wsg, bg, torch.bfloat16).float()
    up = I._int8_matmul(a8, asc, wu, wsu, bu, torch.bfloat16).float()
    want = (torch.nn.functional.silu(gate) * up).to(torch.bfloat16)
    got = I._dispatch_paired_swiglu(a8, asc, wg, wsg, bg, wu, wsu, bu, torch.bfloat16)
    assert torch.equal(got, want)


@requires_mps
def test_paired_swiglu_declines_small_or_mismatched_inputs():
    from _patches import int8_linear_kernel_mps as I
    a8 = torch.zeros(256, 512, dtype=torch.int8, device="mps")
    s = torch.ones(256, device="mps")
    w = torch.zeros(128, 512, dtype=torch.int8, device="mps")
    ws = torch.ones(128, device="mps")
    assert I._int8_paired_swiglu_from_q(a8, s, w, ws, None, w, ws, None, torch.bfloat16) is None   # M < 512
    a8 = torch.zeros(512, 512, dtype=torch.int8, device="mps")
    s = torch.ones(512, device="mps")
    assert I._int8_paired_swiglu_from_q(a8, s, w, ws, None, w, ws[:1], None, torch.bfloat16) is None  # mixed scales
    assert I._int8_paired_swiglu_from_q(a8, s, w, ws, None, w[:64], ws[:64], None, torch.bfloat16) is None


@requires_mps
@pytest.mark.parametrize("B,tzi,q_slice", [(1, None, (100, 612)), (2, None, (40, 600)),
                                           (1, 356, (100, 356)), (2, 356, (100, 612)), (1, 356, (356, 612))])
def test_trimmed_block_equals_the_rows_of_the_full_block(K, fused, monkeypatch, B, tzi, q_slice):
    """The last block only computes the rows the output keeps: they must be bit-identical to the
    same rows of the full block, in plain and edit mode (tzi splits image / reference rows)."""
    L = 612
    blk = _block(B)
    g = torch.Generator().manual_seed(7)
    x = torch.randn(B, L, 512, generator=g).to("mps", torch.bfloat16)
    vec = (torch.randn((2 if tzi is not None else 1) * B, 1, 6 * 512, generator=g) * 0.3).to("mps", torch.bfloat16)
    freqs = _freqs(B, L)
    paired = []
    real = K._int8_paired_swiglu_from_q
    monkeypatch.setattr(K, "_int8_paired_swiglu_from_q", lambda *a: paired.append(1) or real(*a))
    with torch.inference_mode():
        full = K._block_forward(blk, x, vec, freqs, timestep_zero_index=tzi)
        part = K._block_forward(blk, x, vec, freqs, timestep_zero_index=tzi, q_slice=q_slice)
    assert part.shape == (B, q_slice[1] - q_slice[0], 512)
    assert torch.equal(part, full[:, q_slice[0]:q_slice[1]])
    assert paired, "the paired gate/up GEMM did not run"


@requires_mps
def test_fused_int8_block_matches_stock(K, fused):
    """The direct-int8 block (fused residual + norm + quantize, paired gate/up) against the stock
    block on the same int8 weights."""
    blk = _block(3)
    g = torch.Generator().manual_seed(3)
    x = torch.randn(1, 600, 512, generator=g).to("mps", torch.bfloat16)
    vec = (torch.randn(1, 1, 6 * 512, generator=g) * 0.3).to("mps", torch.bfloat16)
    freqs = _freqs(1, 600)
    with torch.inference_mode():
        fast = K._block_forward(blk, x, vec, freqs).float()
        stock = K._orig["SingleStreamBlock"](blk, x, vec, freqs).float()
    assert ((fast - stock).norm() / stock.norm()).item() < 0.02     # W8A8 on both sides: int8 rounding flips only


def _dit(seed):
    import comfy.ldm.krea2.model as km
    import comfy.ops
    torch.manual_seed(seed)
    m = km.SingleStreamDiT(features=512, tdim=256, txtdim=256, heads=4, kvheads=1, multiplier=2, layers=2, patch=2,  # MLP 768
                           channels=4, txtlayers=2, txtheads=2, txtkvheads=2,
                           operations=comfy.ops.disable_weight_init)
    for p in m.parameters():
        p.data.normal_(0, 0.05)
    m = m.to("mps", torch.bfloat16)
    for blk in m.blocks:
        _int8_block(blk)
    return m


@requires_mps
@pytest.mark.parametrize("edit", [False, True])
@pytest.mark.parametrize("B", [1, 2])
def test_dit_forward_with_trimmed_last_block_is_bit_identical(K, fused, monkeypatch, edit, B):
    """SingleStreamDiT._forward with the last block cut to the image rows gives the same output as
    ComfyUI's forward running every row (both over the fused blocks)."""
    m = _dit(B)
    g = torch.Generator().manual_seed(11)
    x = torch.randn(B, 4, 40, 48, generator=g).to("mps", torch.bfloat16)
    ts = torch.tensor([0.7] * B, device="mps")
    ctx = (torch.randn(B, 33, 2 * 256, generator=g) * 0.5).to("mps", torch.bfloat16)
    kw = {}
    if edit:
        kw = {"ref_latents": [torch.randn(B, 4, 40, 48, generator=g).to("mps", torch.bfloat16)],
              "ref_latents_method": "index_timestep_zero"}
    trimmed = []
    real = K._slice_q_act          # only the trimmed last block slices its int8 activations
    monkeypatch.setattr(K, "_slice_q_act", lambda q_act, B_, L, qs0, qs1: trimmed.append(qs1 - qs0) or real(q_act, B_, L, qs0, qs1))
    with torch.inference_mode():
        want = K._orig["SingleStreamDiT._forward"](m, x, ts, ctx, transformer_options={}, **kw)
        assert not trimmed
        got = K._dit_forward(m, x, ts, ctx, transformer_options={}, **kw)
    assert trimmed and set(trimmed) == {20 * 24}, "the last block was not trimmed to the image rows"
    assert got.shape == want.shape and torch.equal(got, want)


@requires_mps
def test_dit_forward_hands_patched_runs_to_comfyui(K, fused, monkeypatch):
    calls = []
    monkeypatch.setitem(K._orig, "SingleStreamDiT._forward", lambda *a, **k: calls.append(1) or "stock")
    m = SimpleNamespace()
    x = torch.zeros(1, 4, 8, 8, device="mps")
    for opts in ({"patches": {"post_input": [lambda d: d]}}, {"seamless_tiling": {"x": True}},
                 {"optimized_attention_override": object()}):
        assert K._dit_forward(m, x, None, None, transformer_options=opts) == "stock"
    assert len(calls) == 3


def test_dit_forward_installs_only_on_the_copied_upstream_version(K, monkeypatch):
    """A whole-forward copy must not replace an upstream forward it wasn't copied from."""
    import comfy.ldm.krea2.model as km
    from _patches import _upstream
    key = "comfy.ldm.krea2.model:SingleStreamDiT._forward"
    assert _upstream.fingerprint(K._orig["SingleStreamDiT._forward"]) in _upstream.KNOWN[key]
    monkeypatch.setattr(K, "_installed", False)
    monkeypatch.setattr(sys, "platform", "darwin")
    for cls in (km.RMSNorm, km.SwiGLU, km.Attention, km.SingleStreamBlock, km.LastLayer):
        monkeypatch.setattr(cls, "forward", K._orig[cls.__name__])
    monkeypatch.setattr(km.SingleStreamDiT, "_forward", K._orig["SingleStreamDiT._forward"])
    monkeypatch.setitem(_upstream.KNOWN, key, {"0000000000000000"})
    monkeypatch.setitem(K._orig, "SingleStreamDiT._forward", K._orig["SingleStreamDiT._forward"])
    K.install()
    assert km.SingleStreamDiT._forward is K._orig["SingleStreamDiT._forward"]
    assert km.SingleStreamBlock.forward is K._block_forward             # the fused blocks still install
