"""Tests for the Ideogram 4 / 4.6 fused block (ideogram4_mps) and the per-layer attention
precision the checkpoint asks for (attention_mps.int8_allowed_by). Each compares against stock."""
import importlib
import os
import sys

import pytest
import torch

from conftest import requires_mps

COMFY = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
D, HEADS, FFN, ADALN = 512, 2, 768, 64


@pytest.fixture(scope="module")
def IG():
    if COMFY not in sys.path:
        sys.path.insert(0, COMFY)
    try:
        import comfy.options
        comfy.options.enable_args_parsing(False)
        im = importlib.import_module("comfy.ldm.ideogram4.model")
    except Exception as e:
        pytest.skip(f"ComfyUI not importable: {e!r}")
    from _patches import ideogram4_mps as IG
    IG._orig.setdefault("block", im.Ideogram4TransformerBlock.forward)
    if IG._orig["block"] is IG._block_forward:
        pytest.skip("patch already installed in this process")
    return IG


def _err(a, ref):
    a, ref = a.cpu().float(), ref.cpu().float()
    return ((a - ref).norm() / ref.norm()).item()


class _Int8Linear(torch.nn.Module):
    """Stand-in for an int8 MixedPrecisionOps Linear: W8A8 through the pack's kernel, reading a
    shared pre-quantized activation like the real seam."""

    def __init__(self, lin):
        super().__init__()
        from types import SimpleNamespace
        w = lin.weight.detach().float()
        scale = w.abs().amax(1, keepdim=True).clamp_min(1e-8) / 127
        self.weight = SimpleNamespace(_qdata=(w / scale).round().clamp(-127, 127).to(torch.int8).contiguous(),
                                      _params=SimpleNamespace(scale=scale.contiguous()))
        self.bias = None
        self.out_features = lin.out_features

    def forward(self, x):
        from _patches import int8_linear_kernel_mps as I
        return I._int8_linear_kernel(x, self.weight._qdata, self.weight._params.scale, None, False)


def _toy_block(int8=False):
    import comfy.ldm.ideogram4.model as im
    import comfy.ops
    torch.manual_seed(3)
    blk = im.Ideogram4TransformerBlock(D, FFN, HEADS, 1e-5, ADALN, operations=comfy.ops.disable_weight_init)
    for p in blk.parameters():
        p.data.normal_(0, 0.05)
    blk.adaln_modulation.weight.data.normal_(0, 0.3)   # gates well into tanh's curve
    for n in (blk.attention_norm1, blk.attention_norm2, blk.ffn_norm1, blk.ffn_norm2,
              blk.attention.norm_q, blk.attention.norm_k):
        n.weight.data.normal_(1.0, 0.1)
    blk = blk.to("mps", torch.bfloat16)
    if int8:
        blk.attention.qkv, blk.attention.o = _Int8Linear(blk.attention.qkv), _Int8Linear(blk.attention.o)
        ff = blk.feed_forward
        ff.w1, ff.w2, ff.w3 = _Int8Linear(ff.w1), _Int8Linear(ff.w2), _Int8Linear(ff.w3)
    return blk


def _inputs(B=1, L=40, seed=0):
    import comfy.ldm.ideogram4.model as im
    from comfy.text_encoders.llama import precompute_freqs_cis
    g = torch.Generator().manual_seed(seed)
    x = (torch.randn(B, L, D, generator=g) * 2).to("mps", torch.bfloat16)
    adaln = torch.randn(B, 1, ADALN, generator=g).to("mps", torch.bfloat16)
    pos = torch.stack([torch.zeros(L), torch.arange(L) // 8, torch.arange(L) % 8], 1).long().to("mps")
    freqs = im._split_half_rope_matrix(precompute_freqs_cis(D // HEADS, pos.transpose(0, 1), 5e6, rope_dims=(24, 20, 20),
                                                            interleaved_mrope=True, device="mps"))
    return x, adaln, freqs


@requires_mps
def test_shaders_verify(IG):
    assert IG._verify()


@requires_mps
@pytest.mark.parametrize("B", [1, 2])
def test_fused_block_matches_stock_with_bf16_projections(IG, B):
    """Plain bf16 projections: the shaders run without quantizing, two timestep rows map by batch."""
    assert IG._ready()
    blk = _toy_block()
    x, adaln, freqs = _inputs(B)
    with torch.inference_mode():
        ref = IG._orig["block"](blk, x, None, freqs, adaln)
        assert IG._eligible(blk, x, adaln)
        got = IG._fused_block(blk, x, None, freqs, adaln, {})
    assert got.shape == ref.shape and _err(got, ref) < 0.01
    assert torch.equal(x, _inputs(B)[0])            # the residual stream input is not modified


@requires_mps
def test_fused_block_int8_quantizes_once_per_projection_input(IG, monkeypatch):
    """With W8A8 projections: same result as stock, but qkv takes the norm shader's int8, w1 and w3
    share one quantization and w2 reads the SwiGLU shader's: only o quantizes on its own (1 pass,
    stock: 5)."""
    from _patches import int8_linear_kernel_mps as I
    assert IG._ready() and I._verify()
    monkeypatch.setattr(IG, "direct_int8_target", lambda x, lin: (lin.weight, False) if isinstance(lin, _Int8Linear) else None)
    monkeypatch.setattr(IG, "quant_target", lambda x, *lins: False if any(isinstance(l, _Int8Linear) for l in lins) else None)
    blk = _toy_block(int8=True)
    x, adaln, freqs = _inputs(2, 64, seed=1)
    calls = []
    orig_q = I._quantize_activation
    monkeypatch.setattr(I, "_quantize_activation", lambda *a: calls.append(a[0].shape) or orig_q(*a))
    with torch.inference_mode():
        ref = IG._orig["block"](blk, x, None, freqs, adaln)
        n_stock = len(calls)
        got = IG._fused_block(blk, x, None, freqs, adaln, {})
    assert n_stock == 5 and len(calls) - n_stock == 1
    assert _err(got, ref) < 0.02          # W8A8 on both sides: int8 rounding flips only


@requires_mps
def test_fused_block_falls_back_to_stock(IG, monkeypatch):
    """fp16, per-token adaLN rows and a patched norm weight run the stock block unchanged."""
    blk = _toy_block()
    x, adaln, freqs = _inputs()
    with torch.inference_mode():
        blk16 = _toy_block().half()
        assert not IG._eligible(blk16, x.half(), adaln.half())
        assert not IG._eligible(blk, x, adaln.expand(1, x.shape[1], ADALN))
        blk.ffn_norm2.weight_function = [lambda w: w]
        assert not IG._eligible(blk, x, adaln)
        assert torch.equal(IG._block_forward(blk, x, None, freqs, adaln), IG._orig["block"](blk, x, None, freqs, adaln))


def test_int8_attention_follows_the_checkpoint_layer_config():
    from _patches import attention_mps as A
    assert A.int8_allowed_by(None)                                         # no config: no opinion
    assert A.int8_allowed_by([{"attention": "comfy_kitchen_int8"}])
    assert A.int8_allowed_by({"attention": "comfy_kitchen_int8"})
    assert not A.int8_allowed_by([])                                       # Ideogram 4.6's full-precision layers
    assert not A.int8_allowed_by([{"attention": "comfy_kitchen_sol", "tau": 1.0}])


@requires_mps
def test_attention_entry_runs_full_precision_layers_without_int8(IG, monkeypatch):
    """The attention seam reads preferred_attention before wrap_attn drops it: a layer whose config
    has no int8 entry reaches the flash kernel with int8 QK^T off; the others as before."""
    from comfy.ldm.modules.attention import ComfyAttention, attention_basic
    from _patches import attention_mps as A
    seen = []
    monkeypatch.setattr(A, "_eligible", lambda q, k, v: True)
    monkeypatch.setattr(A, "_flash", lambda q, k, v, scale, is_causal=False: seen.append(A._full_precision.get())
                        or torch.zeros(q.shape[0], q.shape[2], q.shape[1], q.shape[3], device=q.device, dtype=q.dtype))
    attn = A._make_attention(attention_basic)
    q = torch.randn(1, 2, 8, 64, device="mps", dtype=torch.bfloat16)
    for config, want in (([], True), ([{"attention": "comfy_kitchen_int8"}], False), (None, False)):
        pa = ComfyAttention()
        pa.config = config
        attn(q, q, q, 2, skip_reshape=True, preferred_attention=pa)
        assert seen[-1] is want
    attn(q, q, q, 2, skip_reshape=True)
    assert seen[-1] is False and A._full_precision.get() is False


@requires_mps
def test_flash_skips_int8_qk_for_full_precision_layers(monkeypatch):
    """Above the int8 crossover _flash takes int8 QK^T, except inside a full-precision layer."""
    from _patches import attention_mps as A
    used = []
    monkeypatch.setattr(A, "_use_i8", True)
    monkeypatch.setattr(A, "_cap_ready", lambda key, check: True)
    monkeypatch.setattr(A, "_flash_i8", lambda q, k, v, scale: used.append("i8"))
    monkeypatch.setattr(A, "_flash_bf16", lambda q, k, v, scale, is_causal=False: used.append("bf16"))
    q = torch.zeros(1, 1, 8192, 64, device="mps", dtype=torch.bfloat16)
    A._flash(q, q, q, 0.125)
    token = A._full_precision.set(True)
    try:
        A._flash(q, q, q, 0.125)
    finally:
        A._full_precision.reset(token)
    assert used == ["i8", "bf16"]


class _EstimateModel:
    """Enough of a BaseModel for memory_required (Ideogram 4's factor and conds)."""
    memory_usage_factor = 11.6
    memory_usage_factor_conds = ("ref_latents",)
    memory_usage_shape_process = {}

    def get_dtype_inference(self):
        return torch.bfloat16


def test_memory_estimate_uses_the_flash_formula_while_the_pack_attention_runs(IG, monkeypatch):
    """2 MP Ideogram: ComfyUI's estimate on MPS is the score-matrix one (~28 GiB, so the text
    encoder is unloaded every image); with the pack's flash kernel it is ComfyUI's own flash figure."""
    import comfy.model_base as mb
    import comfy.model_management as mm
    from _patches import attention_mps as A
    assert "memory_required" not in mb.Ideogram4.__dict__
    shape, conds = [2, 128, 110, 74], {"ref_latents": [[1, 128, 64, 64]]}
    m = _EstimateModel()
    monkeypatch.setattr(mm, "xformers_enabled", lambda: False)
    monkeypatch.setattr(mm, "pytorch_attention_flash_attention", lambda: False)
    stock = mb.BaseModel.memory_required(m, shape, conds)
    monkeypatch.setattr(mm, "pytorch_attention_flash_attention", lambda: True)
    flash = mb.BaseModel.memory_required(m, shape, conds)
    monkeypatch.setattr(mm, "pytorch_attention_flash_attention", lambda: False)
    try:
        IG._install_memory_estimate()
        est = mb.Ideogram4.memory_required
        monkeypatch.setattr(A, "_installed", True)
        assert est(m, shape, conds) == pytest.approx(flash, rel=1e-9) and flash < stock / 7
        assert mb.Krea2.memory_required(m, shape, conds) == stock          # other models: unchanged
        monkeypatch.setattr(A, "_installed", False)                        # ASFP8_ATTENTION=off
        assert est(m, shape, conds) == stock
        monkeypatch.setattr(A, "_installed", True)
        monkeypatch.setattr(mm, "pytorch_attention_flash_attention", lambda: True)
        assert est(m, shape, conds) == flash                               # never scaled twice
    finally:
        if "memory_required" in mb.Ideogram4.__dict__:
            del mb.Ideogram4.memory_required
        IG._orig.pop("memory_required", None)
