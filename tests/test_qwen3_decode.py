"""Tests for the fused M=1 Qwen3 / Qwen3-VL / Llama INT8 decode patch (qwen3_decode_mps)."""
import importlib
import os
import sys
from types import SimpleNamespace

import pytest
import torch

from conftest import requires_mps

COMFY = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


@pytest.fixture(scope="module")
def Q():
    if COMFY not in sys.path:
        sys.path.insert(0, COMFY)
    try:
        import comfy.options
        comfy.options.enable_args_parsing(False)
        lm = importlib.import_module("comfy.text_encoders.llama")
    except Exception as e:
        pytest.skip(f"ComfyUI not importable: {e!r}")
    from _patches import qwen3_decode_mps as Q
    Q._orig.setdefault("block", lm.TransformerBlock.forward)
    Q._orig.setdefault("attn", lm.Attention.forward)
    Q._orig.setdefault("mlp", lm.MLP.forward)
    return Q


def _err(a, ref):
    a, ref = a.cpu().float(), ref.cpu().float()
    return ((a - ref).norm() / ref.norm().clamp_min(1e-12)).item()


class _Int8Linear(torch.nn.Module):
    """Stand-in for an INT8 ConvRot/plain MixedPrecisionOps Linear."""

    def __init__(self, lin, convrot=True):
        super().__init__()
        self.convrot = convrot
        w = lin.weight.detach().float()
        if convrot:
            # Rotate columns by ConvRot H256 so W8A8 forward matches bf16 linear closely
            from _patches import int8_linear_kernel_mps as I
            assert I._int8_ready()
            w_mps = lin.weight.detach().to("mps", torch.bfloat16).contiguous()
            q, s = I._quantize_activation(w_mps, True)
            self.weight = SimpleNamespace(_qdata=q.contiguous(), _params=SimpleNamespace(scale=s.view(-1, 1).contiguous()))
        else:
            scale = w.abs().amax(1, keepdim=True).clamp_min(1e-8) / 127.0
            self.weight = SimpleNamespace(
                _qdata=(w / scale).round().clamp(-127, 127).to(torch.int8).to("mps").contiguous(),
                _params=SimpleNamespace(scale=scale.to("mps").contiguous()),
            )
        self.bias = None if lin.bias is None else lin.bias.detach().to("mps", torch.bfloat16).contiguous()
        self.out_features = lin.out_features
        self.in_features = lin.in_features

    def forward(self, x):
        from _patches import int8_linear_kernel_mps as I
        return I._int8_linear_kernel(x, self.weight._qdata, self.weight._params.scale, self.bias, self.convrot)


def _toy_block(D=512, H=4, Hkv=2, F=768, q_norm="gemma3", k_norm="gemma3",
               qkv_bias=False, rms_norm_add=False, convrot=True, mlp_activation="silu",
               merged_qkv=False):
    import comfy.ops
    import comfy.text_encoders.llama as lm

    cfg = SimpleNamespace(
        hidden_size=D,
        intermediate_size=F,
        num_attention_heads=H,
        num_key_value_heads=Hkv,
        head_dim=128,
        rms_norm_eps=1e-6,
        rms_norm_add=rms_norm_add,
        mlp_activation=mlp_activation,
        qkv_bias=qkv_bias,
        q_norm=q_norm,
        k_norm=k_norm,
        merged_qkv=merged_qkv,
        merged_mlp=False,
    )
    torch.manual_seed(17)
    blk = lm.TransformerBlock(cfg, index=0, device="cpu", dtype=torch.bfloat16, ops=comfy.ops.disable_weight_init)
    for p in blk.parameters():
        p.data.normal_(0, 0.05)
    for n in (blk.input_layernorm, blk.post_attention_layernorm, blk.self_attn.q_norm, blk.self_attn.k_norm):
        if n is not None:
            n.weight.data.normal_(1.0, 0.1)
    blk = blk.to("mps", torch.bfloat16)
    if not merged_qkv:
        blk.self_attn.q_proj = _Int8Linear(blk.self_attn.q_proj, convrot=convrot)
        blk.self_attn.k_proj = _Int8Linear(blk.self_attn.k_proj, convrot=convrot)
        blk.self_attn.v_proj = _Int8Linear(blk.self_attn.v_proj, convrot=convrot)
        blk.self_attn.o_proj = _Int8Linear(blk.self_attn.o_proj, convrot=convrot)
        blk.self_attn.combined_qkv = comfy.ops.CombinedLinear((blk.self_attn.q_proj, blk.self_attn.k_proj, blk.self_attn.v_proj))
    blk.mlp.gate_proj = _Int8Linear(blk.mlp.gate_proj, convrot=convrot)
    blk.mlp.up_proj = _Int8Linear(blk.mlp.up_proj, convrot=convrot)
    blk.mlp.down_proj = _Int8Linear(blk.mlp.down_proj, convrot=convrot)
    blk.mlp.combined_gate_up = comfy.ops.CombinedLinear((blk.mlp.gate_proj, blk.mlp.up_proj))
    return blk


@requires_mps
def test_qwen3_decode_shaders_verify(Q):
    assert Q._verify()


@requires_mps
@pytest.mark.parametrize("cfg", [
    # Qwen3-VL-8B style (q_norm + k_norm, no bias, ConvRot=True)
    dict(D=512, H=4, Hkv=2, F=768, q_norm="gemma3", k_norm="gemma3", qkv_bias=False, convrot=True),
    # Qwen3-4B style (Nq = 6*128 = 768 != D = 512!)
    dict(D=512, H=6, Hkv=2, F=768, q_norm="gemma3", k_norm="gemma3", qkv_bias=False, convrot=True),
    # Qwen2.5 / Llama style (no q/k norm, qkv_bias=True, ConvRot=False)
    dict(D=512, H=4, Hkv=2, F=768, q_norm=None, k_norm=None, qkv_bias=True, convrot=False),
])
def test_qwen3_decode_matches_stock_block(Q, monkeypatch, cfg):
    """Fused M=1 decode matches stock TransformerBlock across multiple decode positions
    (including in-place update of x and KV cache writes)."""
    import comfy.ldm.modules.attention as ca
    import comfy.text_encoders.llama as lm

    assert Q._ready()
    monkeypatch.setattr(Q, "direct_int8_target",
                        lambda x, lin: (lin.weight, lin.convrot) if isinstance(lin, _Int8Linear) else None)
    blk = _toy_block(**cfg)
    D, Hkv, cap = cfg["D"], cfg["Hkv"], 48
    g = torch.Generator().manual_seed(23)
    k_init = (torch.randn(1, Hkv, cap, 128, generator=g) * 0.5).to("mps", torch.bfloat16)
    v_init = (torch.randn(1, Hkv, cap, 128, generator=g) * 0.5).to("mps", torch.bfloat16)
    opt_attn = ca.optimized_attention_for_device(torch.device("mps"), mask=False, small_input=True)

    with torch.inference_mode():
        for idx in (0, 1, 7, 36):
            x0 = (torch.randn(1, 1, D, generator=g) * 1.5).to("mps", torch.bfloat16)
            pos = torch.tensor([[idx]], device="mps")
            freqs = lm.precompute_freqs_cis(128, pos, 1000000.0, device="mps")

            x_ref = x0.clone()
            k_ref, v_ref = k_init.clone(), v_init.clone()
            out_ref, kv_ref = Q._orig["block"](blk, x_ref, None, freqs, opt_attn, (k_ref, v_ref, idx))

            x_got = x0.clone()
            k_got, v_got = k_init.clone(), v_init.clone()
            params = Q._decode_params(blk, x_got, None, freqs, opt_attn, (k_got, v_got, idx))
            assert params is not None
            out_got, kv_got = Q._fused_decode(blk, x_got, params)

            assert out_got is x_got  # matches stock torch.add(..., out=output)
            assert kv_got[2] == idx + 1 and kv_got[0] is k_got and kv_got[1] is v_got
            assert _err(out_got, out_ref) < 0.02   # W8A8 on both sides: FP32 softmax vs BF16 SDPA + int8 rounding flips
            assert _err(k_got[:, :, idx], k_ref[:, :, idx]) < 0.01
            assert torch.equal(v_got[:, :, idx], v_ref[:, :, idx])


@requires_mps
def test_qwen3_decode_fallback_guards(Q, monkeypatch):
    """Prefill (seq_len>1), masked, B>1, full KV cache, hooks, merged_qkv, and non-SwiGLU
    cleanly decline the fused path and run stock TransformerBlock."""
    import comfy.ldm.modules.attention as ca
    import comfy.text_encoders.llama as lm

    assert Q._ready()
    monkeypatch.setattr(Q, "direct_int8_target",
                        lambda x, lin: (lin.weight, lin.convrot) if isinstance(lin, _Int8Linear) else None)
    blk = _toy_block(D=512, H=4, Hkv=2, F=768)
    opt_attn = ca.optimized_attention_for_device(torch.device("mps"), mask=False, small_input=True)
    x = torch.randn(1, 1, 512, device="mps", dtype=torch.bfloat16)
    k = torch.zeros(1, 2, 16, 128, device="mps", dtype=torch.bfloat16)
    v = torch.zeros_like(k)
    freqs = lm.precompute_freqs_cis(128, torch.tensor([[3]], device="mps"), 1000000.0, device="mps")

    assert Q._decode_params(blk, x, None, freqs, opt_attn, (k, v, 3)) is not None
    # Prefill seq_len=4
    assert Q._decode_params(blk, torch.randn(1, 4, 512, device="mps", dtype=torch.bfloat16), None, freqs, opt_attn, (k, v, 3)) is None
    # Batch size 2
    assert Q._decode_params(blk, torch.randn(2, 1, 512, device="mps", dtype=torch.bfloat16), None, freqs, opt_attn, (k, v, 3)) is None
    # Non-null attention mask
    assert Q._decode_params(blk, x, torch.zeros(1, 1, 1, 4, device="mps", dtype=torch.bfloat16), freqs, opt_attn, (k, v, 3)) is None
    # Full KV cache (index == capacity)
    assert Q._decode_params(blk, x, None, freqs, opt_attn, (k, v, 16)) is None
    # Hook on self_attn
    h = blk.self_attn.register_forward_hook(lambda m, i, o: o)
    try:
        assert Q._decode_params(blk, x, None, freqs, opt_attn, (k, v, 3)) is None
    finally:
        h.remove()
    # Non-SwiGLU MLP
    blk_gelu = _toy_block(D=512, H=4, Hkv=2, F=768, mlp_activation="gelu_pytorch_tanh")
    assert Q._decode_params(blk_gelu, x, None, freqs, opt_attn, (k, v, 3)) is None
    # Merged QKV
    blk_mqkv = _toy_block(D=512, H=4, Hkv=2, F=768, merged_qkv=True)
    assert Q._decode_params(blk_mqkv, x, None, freqs, opt_attn, (k, v, 3)) is None


# ---- per-token logits straight from INT8 weights (BaseQwen3.logits / BaseGenerate.logits) ----

def _exact_logits(x, w8, ws, rot):
    """The checkpoint's own math: (optionally ConvRot-rotated) activation times int8 * scale, in fp64."""
    from comfy_kitchen.tensor.int8_utils import _build_hadamard, _rotate_activation
    xf = x.float()
    if rot:
        xf = _rotate_activation(xf, _build_hadamard(256, dtype=torch.float32).to(x.device), 256)
    return xf.cpu().double() @ (w8.cpu().double() * ws.cpu().double().reshape(-1, 1)).t()


@requires_mps
@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("rot", [True, False])
@pytest.mark.parametrize("per_row", [True, False])
def test_logits_gemv_is_the_exact_int8_product(Q, dt, rot, per_row):
    """N not a multiple of 16 covers the last simdgroup's partial rows."""
    assert Q._logits_ready()
    g = torch.Generator().manual_seed(int(rot) * 2 + int(per_row))
    N, K = 1037, 768
    x = (torch.randn(3, K, generator=g) * 0.5).to(dt).to("mps")
    w8 = torch.randint(-127, 128, (N, K), generator=g, dtype=torch.int8).to("mps")
    ws = (torch.rand(N if per_row else 1, generator=g) * 0.02 + 0.005).to("mps")
    got = Q._dispatch_w8a32_logits(x, w8, ws.reshape(-1, 1) if per_row else ws, rot)
    ref = _exact_logits(x, w8, ws, rot)
    assert got.shape == (3, 1, N) and got.dtype == dt
    # only the final rounding to the output dtype separates them
    assert torch.equal(got.reshape(3, N).cpu(), ref.to(dt)) or _err(got.reshape(3, N), ref.float()) < 1e-3


def _vocab_module(n=1037, k=512, **attrs):
    from comfy_kitchen.tensor import QuantizedTensor
    m = SimpleNamespace(weight=QuantizedTensor.from_float((torch.randn(n, k) * 0.05).to(torch.bfloat16),
                                                          "TensorWiseINT8Layout").to("mps"),
                        weight_function=[], bias_function=[], _full_precision_mm_config=False)
    for a, v in attrs.items():
        setattr(m, a, v)
    return m


@requires_mps
def test_int8_logits_use_the_last_token_and_match_stock(Q):
    """Same [B, 1, vocab] as stock's F.linear(x[:, -1:], dequantized table), from the int8 weights."""
    assert Q._logits_ready()
    m = _vocab_module()
    x = torch.randn(2, 5, 512, device="mps", dtype=torch.bfloat16)
    got = Q._try_int8_logits(m, x)
    stock = torch.nn.functional.linear(x[:, -1:], m.weight.dequantize().to(x.dtype))
    assert got is not None and got.shape == stock.shape == (2, 1, 1037)
    assert _err(got, stock) < 1e-2                     # stock rounds the dequantized table to bf16 first


@requires_mps
def test_int8_logits_decline_what_they_cannot_read(Q):
    x = torch.randn(1, 3, 512, device="mps", dtype=torch.bfloat16)
    plain = SimpleNamespace(weight=torch.randn(64, 512, device="mps", dtype=torch.bfloat16), weight_function=[])
    assert Q._try_int8_logits(plain, x) is None                                       # not int8
    assert Q._try_int8_logits(_vocab_module(weight_function=[lambda w: w]), x) is None  # LoRA / hooks patch the weight
    assert Q._try_int8_logits(_vocab_module(_full_precision_mm_config=True), x) is None
    assert Q._try_int8_logits(_vocab_module(), x.cpu()) is None                         # not on MPS
    assert Q._try_int8_logits(_vocab_module(), torch.randn(17, 1, 512, device="mps", dtype=torch.bfloat16)) is None
    assert Q._try_int8_logits(_vocab_module(k=320), torch.randn(1, 1, 320, device="mps", dtype=torch.bfloat16)) is None
    assert Q._try_int8_logits(_vocab_module(), x.float()) is None                       # fp32 activations


def test_logits_routing(Q, monkeypatch):
    """BaseQwen3: only a tied table (no lm_head) takes the kernel. BaseGenerate: lm_head when present."""
    seen = []
    monkeypatch.setattr(Q, "_try_int8_logits", lambda mod, x: seen.append(mod) or "kernel")
    monkeypatch.setitem(Q._orig, "qwen3_logits", lambda self, x: "stock-qwen3")
    monkeypatch.setitem(Q._orig, "gen_logits", lambda self, x: "stock-gen")
    emb, head = object(), object()
    tied = SimpleNamespace(model=SimpleNamespace(config=SimpleNamespace(lm_head=False), embed_tokens=emb))
    untied = SimpleNamespace(model=SimpleNamespace(config=SimpleNamespace(lm_head=True), embed_tokens=emb, lm_head=head))
    assert Q._qwen3_logits(tied, None) == "kernel" and seen[-1] is emb
    n = len(seen)
    assert Q._qwen3_logits(untied, None) == "stock-qwen3" and len(seen) == n
    assert Q._gen_logits(untied, None) == "kernel" and seen[-1] is head
    assert Q._gen_logits(SimpleNamespace(model=SimpleNamespace(embed_tokens=emb)), None) == "kernel" and seen[-1] is emb
    monkeypatch.setattr(Q, "_try_int8_logits", lambda mod, x: None)
    assert Q._qwen3_logits(tied, None) == "stock-qwen3" and Q._gen_logits(untied, None) == "stock-gen"


def _reinstall(Q, lm, monkeypatch):
    """Run install() over the unpatched functions, and put everything back after the test."""
    for cls, name, key in ((lm.BaseQwen3, "logits", "qwen3_logits"), (lm.BaseGenerate, "logits", "gen_logits"),
                           (lm.BaseGenerate, "_logits", "gen_logits"), (lm.TransformerBlock, "forward", "block")):
        if not hasattr(cls, name):
            continue
        fn = getattr(cls, name)
        monkeypatch.setattr(cls, name, Q._orig[key] if fn.__module__ == Q.__name__ else fn)
    for key in ("qwen3_logits", "gen_logits"):
        monkeypatch.setitem(Q._orig, key, None)
    monkeypatch.setattr(Q, "_installed", False)
    Q.install()


@requires_mps
def test_an_override_of__logits_still_applies(Q, monkeypatch):
    """ComfyUI 0.50: BaseGenerate.logits calls _logits, which Muse-Glimmer overrides to scale and softcap."""
    import comfy.text_encoders.llama as lm
    if not hasattr(lm.BaseGenerate, "_logits"):
        pytest.skip("ComfyUI before 0.50")
    assert Q._logits_ready()
    _reinstall(Q, lm, monkeypatch)
    used = []
    kernel = Q._dispatch_w8a32_logits
    monkeypatch.setattr(Q, "_dispatch_w8a32_logits", lambda *a: used.append(1) or kernel(*a))
    head = _vocab_module(comfy_cast_weights=False)

    class Capped(lm.BaseGenerate):
        model = SimpleNamespace(lm_head=head)

        def _logits(self, input):
            return torch.tanh(super()._logits(input) * 0.2 / 20.0) * 20.0

    x = torch.randn(1, 5, 512, device="mps", dtype=torch.bfloat16)
    full = torch.nn.functional.linear(x, head.weight.dequantize().to(x.dtype))
    ref = torch.tanh(full * 0.2 / 20.0) * 20.0
    one = Capped().logits(x)
    assert used == [1] and one.shape == (1, 1, 1037) and _err(one, ref[:, -1:]) < 1e-2
    # speculative decoding asks for several rows at once: all of them, from ComfyUI's own code
    monkeypatch.setitem(Q._orig, "gen_logits", lambda self, i: torch.nn.functional.linear(i, head.weight.dequantize().to(i.dtype)))
    several = Capped()._logits(x)
    assert used == [1] and several.shape == (1, 5, 1037) and _err(several, ref) < 1e-6


def test_comfyui_without__logits_keeps_the_logits_hook(Q, monkeypatch):
    import comfy.text_encoders.llama as lm
    from _patches import _upstream
    if hasattr(lm.BaseGenerate, "_logits"):
        monkeypatch.delattr(lm.BaseGenerate, "_logits")
    monkeypatch.setattr(_upstream, "allow", lambda *a: True)
    _reinstall(Q, lm, monkeypatch)
    assert lm.BaseGenerate.logits is Q._gen_logits and not hasattr(lm.BaseGenerate, "_logits")


def test_logits_switch_off_keeps_stock(Q, monkeypatch):
    import comfy.text_encoders.llama as lm
    monkeypatch.setenv("ASFP8_INT8_LOGITS", "off")
    for name in ("BaseQwen3", "BaseGenerate"):
        monkeypatch.setattr(getattr(lm, name), "logits", getattr(lm, name).logits)
    monkeypatch.setattr(lm.TransformerBlock, "forward", lm.TransformerBlock.forward)
    monkeypatch.setattr(Q, "_installed", False)
    stock = (lm.BaseQwen3.logits, lm.BaseGenerate.logits)
    Q.install()
    assert (lm.BaseQwen3.logits, lm.BaseGenerate.logits) == stock
