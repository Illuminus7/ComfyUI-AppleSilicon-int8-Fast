"""Correctness & numerical fidelity tests for all lossless improvements across the patch pack.

Pure functional/numerical verification — no timing or benchmarking.
"""
import importlib
import os
import sys
import types

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from conftest import requires_mps

COMFY = os.environ.get(
    "ASFP8_COMFY_PATH",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")),
)


def _err(a, ref):
    return ((a.cpu().float() - ref.cpu().float()).norm() / ref.cpu().float().norm().clamp_min(1e-12)).item()


def _import_comfy(modname="comfy.ops"):
    if COMFY not in sys.path:
        sys.path.insert(0, COMFY)
    try:
        import comfy.options
        comfy.options.enable_args_parsing(False)
        return importlib.import_module(modname)
    except Exception as e:
        pytest.skip(f"ComfyUI not importable: {e!r}")


# ===========================================================================
# Step 1: Upstream fingerprinting, lifecycle, MLX gating, psutil, Wan swap
# ===========================================================================

def test_upstream_known_keys_include_new_targets():
    from _patches import _upstream
    for key in (
        "comfy.ldm.minimax.model:_mod_gate",
        "comfy.ldm.minimax.model:DiTBlock.forward",
        "comfy.ops:linear_input_act",
        "comfy.ops:cast_bias_weight",
        "comfy.weight_adapter.bypass:BypassForwardHook._bypass_forward",
        "comfy.float:stochastic_rounding",
        "comfy.ldm.lightricks.av_model:BasicAVTransformerBlock.forward",
    ):
        assert key in _upstream.KNOWN and len(_upstream.KNOWN[key]) >= 1


@requires_mps
def test_mps_fast_free_only_arms_when_both_flags_true(monkeypatch):
    from _patches import mps_fast_free as MFF
    flags_queue = [
        {"free_memory": True, "unload_models": False},
        {"free_memory": False, "unload_models": True},
        {"free_memory": True, "unload_models": True},
    ]

    class FakePromptQueue:
        def get_flags(self, reset=True):
            return flags_queue.pop(0)

    monkeypatch.setitem(sys.modules, "execution", types.SimpleNamespace(PromptQueue=FakePromptQueue))
    fake_mm = types.SimpleNamespace(
        unload_all_models=lambda *a, **k: None,
        soft_empty_cache=lambda force=False: None,
        current_loaded_models=[],
    )
    monkeypatch.setitem(sys.modules, "comfy.model_management", fake_mm)
    monkeypatch.setattr(MFF, "_installed", False)
    monkeypatch.setattr(MFF, "_pending", False)
    monkeypatch.setenv("APPLESILICON_FAST_FREE", "on")
    MFF.install()

    pq = FakePromptQueue()
    pq.get_flags(reset=True)
    assert MFF._pending is False
    pq.get_flags(reset=True)
    assert MFF._pending is False
    pq.get_flags(reset=True)
    assert MFF._pending is True


@requires_mps
def test_mps_te_offload_materializes_generator(monkeypatch):
    from _patches import mps_te_offload as TEO

    seen_models = []

    class FakeBaseModel:
        pass

    class FakePatcher:
        is_clip = False
        load_device = torch.device("mps")
        model = FakeBaseModel()

        def model_size(self):
            return 1 << 20

        def loaded_size(self):
            return 0

    class FakeMM:
        current_loaded_models = []

        @staticmethod
        def load_models_gpu(models, *args, **kwargs):
            seen_models.append(list(models))
            return "ok"

    fake_mm = FakeMM()
    monkeypatch.setitem(sys.modules, "comfy.model_management", fake_mm)
    monkeypatch.setitem(sys.modules, "comfy.model_base", types.SimpleNamespace(BaseModel=FakeBaseModel))
    monkeypatch.setattr(TEO, "_installed", False)
    monkeypatch.setenv("APPLESILICON_TE_OFFLOAD", "auto")
    TEO.install()

    p1 = FakePatcher()
    # One-shot generator must be materialized once, not exhausted before orig sees it.
    res = fake_mm.load_models_gpu(m for m in [p1])
    assert res == "ok"
    assert seen_models == [[p1]]


def test_mlx_textgen_model_size_guards_and_enabled_backends(monkeypatch):
    from _patches import mlx_textgen as MLX
    from _patches import _mlx_gemma3, _mlx_qwen3vl

    def _sub(cls_name, model_type=None, transformer_type=None):
        cls = type(cls_name, (), {})
        tr = cls()
        if model_type is not None:
            tr.model_type = model_type
        if transformer_type is not None:
            tr.transformer_type = transformer_type
        return types.SimpleNamespace(transformer=tr)

    # Exact 4B Qwen3-VL matches; 2B/8B/32B must NOT match
    assert MLX._backend_for("qwen3vl_4b", _sub("Qwen3VL", model_type="qwen3vl_4b")) is _mlx_qwen3vl
    assert MLX._backend_for("qwen3vl_8b", _sub("Qwen3VL", model_type="qwen3vl_8b")) is None
    assert MLX._backend_for("qwen3vl_32b", _sub("Qwen3VL")) is None
    assert MLX._backend_for("qwen3vl_2b", _sub("Qwen3VL_2B")) is None

    # Exact 12B Gemma3 matches; 4B/27B must NOT match
    assert MLX._backend_for("gemma3_12b", _sub("Gemma3", transformer_type="gemma3")) is _mlx_gemma3
    assert MLX._backend_for("gemma3_4b", _sub("Gemma3", transformer_type="gemma3")) is None
    assert MLX._backend_for("gemma3_27b", _sub("Gemma3_27B")) is None

    # _enabled_backends gates _route
    monkeypatch.setattr(MLX, "_enabled_backends", (_mlx_gemma3,))
    monkeypatch.setattr(MLX, "_logged_miss", False)
    cond = types.SimpleNamespace(_modules={"qwen3vl_4b": _sub("Qwen3VL", model_type="qwen3vl_4b")})
    tok = types.SimpleNamespace(qwen3vl_4b=types.SimpleNamespace(tokenizer=object()))
    assert MLX._route(cond, tok) == (None, None)


def test_psutil_vmstat_clamps_nonnegative_free(monkeypatch):
    from _patches import psutil_vmstat as PV

    fake_out = (
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
        "Pages free:                               100.\n"
        "Pages active:                            1000.\n"
        "Pages inactive:                          2000.\n"
        "Pages speculative:                        500.\n"
        "Pages wired down:                        3000.\n"
        "Pages occupied by compressor:            4000.\n"
    ).encode()
    called_cmds = []

    def fake_check_output(cmd, *a, **k):
        called_cmds.append(cmd)
        return fake_out

    monkeypatch.setattr(PV.subprocess, "check_output", fake_check_output)
    monkeypatch.setattr(PV, "_TOTAL", 64 << 30)
    vm = PV._virtual_memory_vmstat()
    assert vm is not None
    assert called_cmds[0][0] == "/usr/bin/vm_stat"
    assert vm.free == 0  # clamped: 100 - 500 -> 0, not negative


@requires_mps
def test_wan_blockswap_moves_only_offloaded_blocks_on_every_run(monkeypatch):
    from _patches import wan_blockswap_mps as WB

    moved = []

    class FakeBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.zeros(4))

        def to(self, *args, **kwargs):
            moved.append(args)
            return super().to(*args, **kwargs)

    class FakeWanModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.main_device = torch.device("mps")
            self.blocks_to_swap = 4
            self.offload_txt_emb = True
            self.offload_img_emb = True
            self.blocks = nn.ModuleList([FakeBlock(), FakeBlock()])

        def forward(self, x):
            return x

    fake_mod = types.SimpleNamespace(WanModel=FakeWanModel)
    WB._patch_wanmodel(fake_mod)
    m = FakeWanModel()
    m(torch.zeros(1))
    assert len(moved) == 2 and m.blocks_to_swap == 0
    m(torch.zeros(1))
    assert len(moved) == 2  # resident blocks are not moved again
    # the wrapper's sampler calls block_swap() at the start of each run, sending blocks back
    # to the CPU; the next forward must make them resident again
    nn.Module.to(m.blocks[1], "cpu")
    m.blocks_to_swap = 4
    m(torch.zeros(1))
    assert len(moved) == 3 and m.blocks[1].w.device.type == "mps" and m.blocks_to_swap == 0


# ===========================================================================
# Step 2: as_uint8_view, lora_bypass, fp8 strided, NVFP4
# ===========================================================================

@requires_mps
def test_as_uint8_view_is_zero_copy_on_cpu_and_mps():
    from _patches._common import as_uint8_view
    for dev in ("cpu", "mps"):
        t = torch.randn(16, 32).to(torch.float8_e4m3fn).to(dev)
        u = as_uint8_view(t)
        assert u.dtype == torch.uint8 and u.shape == t.shape
        assert u.data_ptr() == t.data_ptr()


@requires_mps
def test_lora_bypass_caches_pair_and_matches_reference():
    _import_comfy("comfy.weight_adapter.bypass")
    from comfy.weight_adapter.bypass import BypassForwardHook
    from comfy.weight_adapter.lora import LoRAAdapter
    from _patches import lora_bypass_mps as LB

    LB.install()
    g = torch.Generator().manual_seed(7)
    x = torch.randn(2, 16, 64, generator=g).to("mps", torch.bfloat16)
    base_lin = nn.Linear(64, 128, bias=False).to("mps", torch.bfloat16)
    # LoRA stored in float32 on MPS while compute is bfloat16 -> exercises cast cache!
    up = (torch.randn(128, 8, generator=g) * 0.1).to("mps", torch.float32)
    down = (torch.randn(8, 64, generator=g) * 0.1).to("mps", torch.float32)
    adapter = LoRAAdapter("test_lora", (up, down, 4.0, None, None, None))
    hook = BypassForwardHook(base_lin, adapter, multiplier=0.75)
    hook.inject()
    # Simulate a quantized base layer where LoRA stays in float32 while compute is bfloat16
    up_mps = adapter.weights[0].to(dtype=torch.float32)
    down_mps = adapter.weights[1].to(dtype=torch.float32)
    adapter.weights = (up_mps, down_mps, *adapter.weights[2:])
    uid = id(up_mps)
    try:
        out1 = base_lin(x)
        assert uid in LB._cast_cache
        cached_entry = LB._cast_cache[uid]
        assert cached_entry[2].dtype == torch.bfloat16 and cached_entry[3].dtype == torch.bfloat16
        out2 = base_lin(x)
        # Cache reused (same cached tensors, no per-step re-cast)
        assert LB._cast_cache[uid][2].data_ptr() == cached_entry[2].data_ptr()
        assert LB._cast_cache[uid][3].data_ptr() == cached_entry[3].data_ptr()
    finally:
        hook.eject()

    ref = base_lin(x).float() + ((x.float() @ down_mps.float().t()) @ up_mps.float().t()) * (4.0 / 8.0 * 0.75)
    assert _err(out1, ref) < 0.01 and torch.equal(out1, out2)

    # Verify weakref eviction frees cached entry once `up_mps` is collected
    import gc
    del cached_entry, adapter, hook, up_mps, down_mps
    gc.collect()
    assert uid not in LB._cast_cache


@requires_mps
def test_lora_bypass_handles_inference_mode_lora_weights():
    """The model streamer loads LoRAs under torch.inference_mode, and an inference tensor has
    no version counter: reading up._version for the cast-cache key raised "Inference tensors
    do not track version counter" at the first step (MiniMax H3 ref2va with a bypass LoRA)."""
    _import_comfy("comfy.weight_adapter.bypass")
    from comfy.weight_adapter.bypass import BypassForwardHook
    from comfy.weight_adapter.lora import LoRAAdapter
    from _patches import lora_bypass_mps as LB

    LB.install()
    g = torch.Generator().manual_seed(9)
    x = torch.randn(2, 16, 64, generator=g).to("mps", torch.bfloat16)
    base_lin = nn.Linear(64, 128, bias=False).to("mps", torch.bfloat16)
    up_cpu = torch.randn(128, 8, generator=g) * 0.1
    down_cpu = torch.randn(8, 64, generator=g) * 0.1
    adapter = LoRAAdapter("test_lora", (up_cpu, down_cpu, 4.0, None, None, None))
    hook = BypassForwardHook(base_lin, adapter, multiplier=0.75)
    hook.inject()
    with torch.inference_mode():  # float32 LoRA, bfloat16 compute: takes the cached-cast path
        up = up_cpu.to("mps", torch.float32)
        down = down_cpu.to("mps", torch.float32)
    assert up.is_inference() and down.is_inference()
    adapter.weights = (up, down, *adapter.weights[2:])
    try:
        with torch.inference_mode():
            out1 = base_lin(x)
            cached = LB._cast_cache[id(up)]
            out2 = base_lin(x)
            assert LB._cast_cache[id(up)][2].data_ptr() == cached[2].data_ptr()  # cast reused
    finally:
        hook.eject()
        LB._cast_cache.pop(id(up), None)
    ref = base_lin(x).float() + ((x.float() @ down_cpu.to("mps").t()) @ up_cpu.to("mps").t()) * (4.0 / 8.0 * 0.75)
    assert _err(out1, ref) < 0.01 and torch.equal(out1, out2)


@requires_mps
def test_lora_bypass_same_dtype_lora_is_not_kept_alive():
    """A LoRA already in the compute dtype needs no cast, so nothing is cached, and its weights
    are freed with the adapter. (Caching up.t() kept up alive through the view's base, so the
    weakref never fired and every reloaded LoRA stayed in GPU memory.)"""
    _import_comfy("comfy.weight_adapter.bypass")
    import gc
    import weakref
    from comfy.weight_adapter.bypass import BypassForwardHook
    from comfy.weight_adapter.lora import LoRAAdapter
    from _patches import lora_bypass_mps as LB

    LB.install()
    g = torch.Generator().manual_seed(8)
    x = torch.randn(2, 16, 64, generator=g).to("mps", torch.bfloat16)
    base_lin = nn.Linear(64, 128, bias=False).to("mps", torch.bfloat16)
    up = (torch.randn(128, 8, generator=g) * 0.1).to("mps", torch.bfloat16)
    down = (torch.randn(8, 64, generator=g) * 0.1).to("mps", torch.bfloat16)
    adapter = LoRAAdapter("test_lora", (up, down, 4.0, None, None, None))
    hook = BypassForwardHook(base_lin, adapter, multiplier=0.5)
    hook.inject()
    up_live = adapter.weights[0]
    uid, alive = id(up_live), weakref.ref(up_live)
    try:
        out = base_lin(x)
    finally:
        hook.eject()
    ref = base_lin(x).float() + ((x.float() @ down.float().t()) @ up.float().t()) * (4.0 / 8.0 * 0.5)
    assert _err(out, ref) < 0.01
    assert uid not in LB._cast_cache
    del adapter, hook, up_live, up, down
    gc.collect()
    assert alive() is None


@requires_mps
@pytest.mark.parametrize("M, N", [(300, 80), (17, 48), (64, 128)])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("hi_first", [True, False])
def test_nvfp4_1thread_per_block_shader_is_bit_exact(M, N, out_dtype, hi_first):
    qmod = pytest.importorskip("comfy_kitchen.backends.eager.quantization")
    from comfy_kitchen.float_utils import to_blocked
    from _patches import comfykitchen_fp8 as C

    orig = getattr(qmod.dequantize_nvfp4, "__wrapped__", None) or qmod.dequantize_nvfp4
    if C._nvfp4_lib is None:
        assert C._nvfp4_verify(
            lambda *a, **k: orig(*[t.cpu() if isinstance(t, torch.Tensor) else t for t in a], **k)
        )()

    g = torch.Generator().manual_seed(M * 13 + N)
    qx = torch.randint(0, 256, (M, N), generator=g, dtype=torch.uint8)
    bs_raw = (torch.rand(M, (N * 2) // 16, generator=g) * 3 + 0.05).to(torch.float8_e4m3fn)
    bs = to_blocked(bs_raw, flatten=False)
    ts = torch.tensor(1.35, dtype=torch.float32)

    if not hi_first and "hi_first" not in orig.__code__.co_varnames:
        pytest.skip("eager dequantize_nvfp4 does not accept hi_first")
    ref = orig(qx, ts, bs, out_dtype, hi_first) if "hi_first" in orig.__code__.co_varnames else orig(qx, ts, bs, out_dtype)
    got = C._nvfp4_mps(qx.to("mps"), ts.to("mps"), bs.to("mps"), out_dtype, hi_first).cpu()
    assert torch.equal(got, ref)


@requires_mps
def test_fp8_strided_on_gpu_view_matches_cpu():
    from _patches import fp8_mps_strided as FS
    FS.install()
    g = torch.Generator().manual_seed(3)
    base = torch.randn(32, 48, generator=g).to(torch.float8_e4m3fn)
    mps_t = base.to("mps").t()[::2, 1::2]
    cpu_t = base.t()[::2, 1::2]
    assert torch.equal(mps_t.contiguous().cpu().view(torch.uint8), cpu_t.contiguous().view(torch.uint8))


# ===========================================================================
# Step 3: FP8 fused epilogue, INT8 single-pass rotq + situ + rms_norm, INT4
# ===========================================================================

@requires_mps
@pytest.mark.parametrize("M, N, K", [(37, 96, 128), (128, 256, 256), (1, 192, 512)])
@pytest.mark.parametrize("per_channel", [False, True])
@pytest.mark.parametrize("has_bias", [False, True])
@pytest.mark.parametrize("out_dtype,code", [(torch.bfloat16, 0), (torch.float16, 1), (torch.float32, 2)])
def test_fp8_fused_epilogue_matches_fp32_ref(M, N, K, per_channel, has_bias, out_dtype, code):
    from _patches import fp8_linear_kernel_mps as F8
    mod = F8._load_kernel()
    if mod is None:
        pytest.skip("fp8_ext unavailable on this machine")
    g = torch.Generator().manual_seed(M + N + K)
    x = torch.randn(M, K, generator=g).to(torch.float16)
    w = (torch.randn(N, K, generator=g) * 0.5).to(torch.float8_e4m3fn)
    w_scale = (torch.rand(N, generator=g) * 0.5 + 0.1) if per_channel else torch.tensor(0.37)
    bias = (torch.randn(N, generator=g) * 0.2) if has_bias else None

    ref = (x.float() @ w.float().t()) * (w_scale.view(1, N) if per_channel else w_scale)
    if bias is not None:
        ref = ref + bias.view(1, N)
    ref = ref.to(out_dtype)

    got = mod.fp8_linear_fused_nt(
        x.to("mps"),
        w.to("mps").view(torch.uint8),
        w_scale.to("mps", torch.float32),
        bias.to("mps", torch.float32) if bias is not None else None,
        code,
        N,
    ).cpu()
    assert got.dtype == out_dtype and got.shape == (M, N)
    assert _err(got, ref) < (0.015 if out_dtype != torch.float32 else 0.005)


@requires_mps
@pytest.mark.parametrize("K", [256, 512, 1024, 2048, 8448, 10240, 16384, 16640])
@pytest.mark.parametrize("rot", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_int8_single_pass_rotq_all_tiers_match_reference(K, rot, dtype):
    from _patches import int8_linear_kernel_mps as I
    if not I._int8_ready():
        pytest.skip("int8 shader unavailable")
    g = torch.Generator().manual_seed(K + int(rot))
    x = (torch.randn(3, K, generator=g) * 2.0).to("mps", dtype)
    q, s = I._quantize_activation(x, rot)

    xf = x.float().cpu()
    if rot:
        from comfy_kitchen.tensor.int8_utils import _build_hadamard
        H = _build_hadamard(256).float()
        xf = (xf.view(3, -1, 256) @ H).reshape(3, K)
    amax = xf.abs().amax(dim=-1)
    s_ref = (amax / 127.0).clamp_min(1e-30)
    q_ref = torch.round(xf / s_ref.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
    assert torch.allclose(s.cpu(), s_ref, rtol=1e-4, atol=1e-6)
    assert (q.cpu().int() - q_ref.int()).abs().max().item() <= 1


@requires_mps
@pytest.mark.parametrize("act", ["situ", "swiglu", "rms_norm"])
@pytest.mark.parametrize("rot", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_int8_fused_linear_input_act_situ_and_rms_norm(act, rot, dtype):
    from _patches import int8_linear_kernel_mps as I
    if not I._int8_ready():
        pytest.skip("int8 shader unavailable")
    assert I._verify_act()

    g = torch.Generator().manual_seed(101 + int(rot))
    K_out = 512
    K_in = 2 * K_out if act in ("situ", "swiglu") else K_out
    x = (torch.randn(5, K_in, generator=g) * 1.5).to("mps", dtype)

    aw = None
    aeps = 0.0
    if act == "rms_norm":
        aw = (torch.randn(K_out, generator=g) * 0.3 + 1.0).to("mps", dtype)
        aeps = 1e-6
        a_ref = F.rms_norm(x.float(), (K_out,), aw.float(), aeps).to(dtype)
    elif act == "situ":
        xh, xg = x.float().chunk(2, dim=-1)
        a_ref = ((4.0 * torch.tanh(xg / 4.0) * torch.sigmoid(xg)) * (25.0 * torch.tanh(xh / 25.0))).to(dtype)
    else:
        gate, up = x.float().chunk(2, dim=-1)
        a_ref = (F.silu(gate) * up).to(dtype)

    out, q, s = I._fused_act_rotq(x, act, rot, True, act_weight=aw, act_eps=aeps)
    _, q2, s2 = I._fused_act_rotq(x, act, rot, False, act_weight=aw, act_eps=aeps)
    qr, sr = I._quantize_activation(a_ref.contiguous(), rot)
    assert torch.equal(q, q2) and torch.equal(s, s2)
    assert _err(out, a_ref) < 0.01
    assert torch.allclose(s.cpu(), sr.cpu(), rtol=2e-2, atol=1e-5)
    assert (q.cpu().int() - qr.cpu().int()).abs().max().item() <= 1


@requires_mps
def test_int8_2p_swiglu_over_16384():
    from _patches import int8_linear_kernel_mps as I
    if not I._int8_ready():
        pytest.skip("int8 shader unavailable")
    K_out = 16640
    g = torch.Generator().manual_seed(17)
    x = torch.randn(2, 2 * K_out, generator=g).to("mps", torch.bfloat16)
    gate, up = x.float().chunk(2, dim=-1)
    a_ref = (F.silu(gate) * up).to(torch.bfloat16)
    out, q, s = I._fused_act_rotq(x, "swiglu", True, True)
    _, q2, s2 = I._fused_act_rotq(x, "swiglu", True, False)
    qr, sr = I._quantize_activation(a_ref.contiguous(), True)
    assert torch.equal(q, q2) and torch.equal(s, s2)
    assert _err(out, a_ref) < 0.01
    assert (q.cpu().int() - qr.cpu().int()).abs().max().item() <= 1


@requires_mps
def test_int8_maybe_dequant_weight_checks_full_precision_config():
    QuantizedTensor = pytest.importorskip("comfy_kitchen.tensor").QuantizedTensor
    from _patches import int8_linear_kernel_mps as I

    w_plain = (torch.randn(32, 64) * 0.1).to("mps", torch.bfloat16)
    qt = QuantizedTensor.from_float(w_plain, "TensorWiseINT8Layout")

    class FakeLinear(nn.Module):
        def __init__(self, w):
            super().__init__()
            self.weight = nn.Parameter(w, requires_grad=False)
            self.bias = None
            self._full_precision_mm = True
            self._full_precision_mm_config = False

    mod = FakeLinear(qt)
    x = torch.randn(2, 64, device="mps", dtype=torch.bfloat16)
    I._maybe_dequant_weight(mod, x)
    assert not isinstance(mod.weight, QuantizedTensor)
    assert mod.weight.dtype == torch.bfloat16 and mod.weight.device.type == "mps"


# ===========================================================================
# Step 4: Fused norm tiers & unified RoPE / rms_rope
# ===========================================================================

@requires_mps
@pytest.mark.parametrize("D", [64, 128, 256, 1536, 4096, 4608])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("use_eps_none", [False, True])
def test_fused_norm_all_three_tiers_and_unaligned(D, dtype, use_eps_none):
    from _patches import fused_norm_mps as FN
    g = torch.Generator().manual_seed(D)
    x = torch.randn(2, 7, D, generator=g).to("mps", dtype)
    w = (torch.randn(D, generator=g) * 0.3 + 1.0).to("mps", dtype)
    sc = (torch.randn(2, 1, D, generator=g) * 0.2).to("mps", dtype)
    sh = (torch.randn(2, 1, D, generator=g) * 0.2).to("mps", dtype)
    eps = None if use_eps_none else 1e-6
    eps_ref = torch.finfo(dtype).eps if eps is None else eps
    ref = F.rms_norm(x.float(), (D,), w.float(), eps_ref) * (1.0 + sc.float()) + sh.float()

    got = FN.fused_rmsnorm_modulate(x, w, eps, sc, sh)
    assert _err(got, ref) < 0.01

    pad = torch.cat([torch.zeros(1, device="mps", dtype=dtype), x.reshape(-1)])
    x_unaligned = pad[1:].view_as(x)
    assert x_unaligned.storage_offset() % 4 != 0
    got_u = FN.fused_rmsnorm_modulate(x_unaligned, w, eps, sc, sh)
    assert _err(got_u, ref) < 0.01


@requires_mps
@pytest.mark.parametrize("D, rot_dim", [(64, 64), (128, 128), (128, 96), (256, 128)])
@pytest.mark.parametrize("bnhd", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("f_fp32", [True, False])
def test_unified_rms_rope_all_8_variants(D, rot_dim, bnhd, dtype, f_fp32):
    er = pytest.importorskip("comfy_kitchen.backends.eager.rope")
    from _patches import rope_fast_mps as R

    g = torch.Generator().manual_seed(D * 7 + rot_dim + int(bnhd))
    B, Hq, Hk, L = 2, 8, 4, 19
    q_shape = (B, L, Hq, D) if bnhd else (B, Hq, L, D)
    k_shape = (B, L, Hk, D) if bnhd else (B, Hk, L, D)
    q = torch.randn(*q_shape, generator=g).to("mps", dtype)
    k = torch.randn(*k_shape, generator=g).to("mps", dtype)
    qw = (torch.randn(D, generator=g) * 0.3 + 1.0).to("mps", dtype)
    kw = (torch.randn(D, generator=g) * 0.3 + 1.0).to("mps", dtype)

    f_dtype = torch.float32 if f_fp32 else dtype
    ang = (
        torch.rand(B, L, 1, rot_dim // 2, generator=g) * 6.0
        if bnhd
        else torch.rand(B, 1, L, rot_dim // 2, generator=g) * 6.0
    )
    freqs = torch.stack([ang.cos(), -ang.sin(), ang.sin(), ang.cos()], -1).reshape(*ang.shape, 2, 2).to("mps", f_dtype)

    # Pair split-half supports partial rot_dim; full-dim variants test all 8 ops!
    if rot_dim < D:
        rq, rk = er.rms_rope_split_half(
            q.float().cpu(), k.float().cpu(), freqs.float().cpu(),
            qw.float().cpu(), kw.float().cpu(), epsilon=1e-6, rot_dim=rot_dim,
        )
        gq, gk = R.rms_rope_split_half_fused(q, k, freqs, qw, kw, epsilon=1e-6, rot_dim=rot_dim)
        assert R._last_backend() == "kernel"
        assert _err(gq, rq) < 0.01 and _err(gk, rk) < 0.01

        qi, ki = q.clone(), k.clone()
        gq_i, gk_i = R.rms_rope_split_half_inplace_fused(qi, ki, freqs, qw, kw, epsilon=1e-6, rot_dim=rot_dim)
        assert R._last_backend() == "kernel"
        assert gq_i.data_ptr() == qi.data_ptr() and gk_i.data_ptr() == ki.data_ptr()
        assert torch.equal(gq_i, gq) and torch.equal(gk_i, gk)
        return

    for split_half in (False, True):
        fn_ref = er.rms_rope_split_half if split_half else er.rms_rope
        fn_mps = R.rms_rope_split_half_fused if split_half else R.rms_rope_fused
        fn_mps_i = R.rms_rope_split_half_inplace_fused if split_half else R.rms_rope_inplace_fused

        rq, rk = fn_ref(q.float().cpu(), k.float().cpu(), freqs.float().cpu(), qw.float().cpu(), kw.float().cpu(), epsilon=1e-6)
        gq, gk = fn_mps(q, k, freqs, qw, kw, epsilon=1e-6)
        assert R._last_backend() == "kernel"
        assert _err(gq, rq) < 0.01 and _err(gk, rk) < 0.01

        qi, ki = q.clone(), k.clone()
        gq_i, gk_i = fn_mps_i(qi, ki, freqs, qw, kw, epsilon=1e-6)
        assert R._last_backend() == "kernel"
        assert gq_i.data_ptr() == qi.data_ptr() and gk_i.data_ptr() == ki.data_ptr()
        assert torch.equal(gq_i, gq) and torch.equal(gk_i, gk)

        fn1_ref = er.rms_rope_split_half1 if split_half else er.rms_rope1
        fn1_mps = R.rms_rope_split_half1_fused if split_half else R.rms_rope1_fused
        fn1_mps_i = R.rms_rope_split_half1_inplace_fused if split_half else R.rms_rope1_inplace_fused

        r1 = fn1_ref(q.float().cpu(), freqs.float().cpu(), qw.float().cpu(), epsilon=1e-6)
        g1 = fn1_mps(q, freqs, qw, epsilon=1e-6)
        assert R._last_backend() == "kernel"
        assert _err(g1, r1) < 0.01

        q1i = q.clone()
        g1i = fn1_mps_i(q1i, freqs, qw, epsilon=1e-6)
        assert R._last_backend() == "kernel"
        assert g1i.data_ptr() == q1i.data_ptr() and torch.equal(g1i, g1)


@requires_mps
def test_rope_strided_zero_copy_and_inplace_pair():
    er = pytest.importorskip("comfy_kitchen.backends.eager.rope")
    from _patches import rope_fast_mps as R

    g = torch.Generator().manual_seed(42)
    B, L, H, D = 2, 23, 6, 128
    qkv = torch.randn(B, L, 3 * H * D, generator=g).to("mps", torch.bfloat16)
    q, k, _ = qkv.view(B, L, 3, H, D).unbind(2)
    q_bhld = q.transpose(1, 2)
    k_bhld = k.transpose(1, 2)
    assert not q_bhld.is_contiguous()

    ang = torch.rand(B, 1, L, D // 2, generator=g) * 6.0
    freqs = torch.stack([ang.cos(), -ang.sin(), ang.sin(), ang.cos()], -1).reshape(B, 1, L, D // 2, 2, 2).to("mps")

    rq, rk = er.apply_rope(q_bhld.float().cpu(), k_bhld.float().cpu(), freqs.float().cpu())
    gq, gk = R.apply_rope_fused_pair(q_bhld, k_bhld, freqs)
    assert _err(gq, rq) < 0.01 and _err(gk, rk) < 0.01

    # Interleaved unbind(2) views share bounding storage, so check_rope_inplace must reject them.
    qkv2 = qkv.clone()
    q2, k2, _ = qkv2.view(B, L, 3, H, D).unbind(2)
    with pytest.raises(ValueError):
        R.apply_rope_inplace_fused_pair(q2.transpose(1, 2), k2.transpose(1, 2), freqs)

    # Non-overlapping strided views mutate in-place accurately.
    q_s = q.clone().transpose(1, 2)
    k_s = k.clone().transpose(1, 2)
    assert not q_s.is_contiguous() and not k_s.is_contiguous()
    R.apply_rope_inplace_fused_pair(q_s, k_s, freqs)
    assert _err(q_s, rq) < 0.01 and _err(k_s, rk) < 0.01


# ===========================================================================
# Step 5: Attention (D=64 regs, lossless causal, attn_precision=fp32), Sol-Attn, NA3D, Conv3D kt=1
# ===========================================================================

@requires_mps
@pytest.mark.parametrize("D", [64, 96, 128])
@pytest.mark.parametrize("Lq, Lk", [(200, 200), (33, 33), (64, 200), (150, 90)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_attention_d64_and_lossless_causal_flash(D, Lq, Lk, dtype):
    from _patches import attention_mps as A
    assert A._verify(D)
    g = torch.Generator().manual_seed(D * 31 + Lq + Lk)
    q = torch.randn(1, 8, Lq, D, generator=g).to("mps", dtype)
    k = torch.randn(1, 4, Lk, D, generator=g).to("mps", dtype)
    v = torch.randn(1, 4, Lk, D, generator=g).to("mps", dtype)

    ref = F.scaled_dot_product_attention(q.float().cpu(), k.float().cpu(), v.float().cpu(), enable_gqa=True)
    got = A._flash(q, k, v, D ** -0.5).transpose(1, 2)
    assert _err(got, ref) < 0.008

    if Lq <= Lk:
        ref_c = F.scaled_dot_product_attention(
            q.float().cpu(), k.float().cpu(), v.float().cpu(), is_causal=True, enable_gqa=True
        )
        got_c = A._flash(q, k, v, D ** -0.5, is_causal=True).transpose(1, 2)
        assert _err(got_c, ref_c) < 0.008


@requires_mps
def test_attention_respects_attn_precision_float32():
    from _patches import attention_mps as A
    orig_called = []

    def fake_orig(q, k, v, heads, **kw):
        orig_called.append(kw.get("attn_precision"))
        return q

    wrapped = A._make_attention(fake_orig)
    q = torch.randn(1, 4, 64, 128, device="mps", dtype=torch.bfloat16)
    wrapped(q, q, q, 4, skip_reshape=True, attn_precision=torch.float32)
    assert orig_called == [torch.float32]


@requires_mps
def test_sol_attn_q_offset_fallback_and_shader_accuracy():
    pytest.importorskip("comfy_kitchen.backends.eager.sol_attn")
    from _patches import sol_attn_mps as SA
    assert SA._verify()

    orig_calls = []
    SA._orig["sol_attn"] = lambda *a, **kw: (orig_calls.append(kw.get("q_offset")), "fallback")[1]
    q = torch.randn(1, 300, 2, 128, device="mps", dtype=torch.bfloat16)
    assert SA.sol_attn(q, q, q, q_offset=16) == "fallback"
    assert orig_calls == [16]


@requires_mps
def test_na3d_large_kernel_size_falls_back():
    from _patches import na3d_mps as NA
    orig_calls = []
    old_orig = NA._orig
    try:
        NA._orig = lambda *a, **kw: (orig_calls.append(a[3]), "fallback")[1]
        # Spatial T=252 so clamped kernel min(251, 252) == 251 > 250 -> must fall back.
        q = torch.randn(1, 252, 1, 1, 1, 64, device="mps", dtype=torch.bfloat16)
        assert NA._na3d(q, q, q, (251, 1, 1), None, None) == "fallback"
        assert orig_calls == [(251, 1, 1)]
    finally:
        NA._orig = old_orig


@requires_mps
@pytest.mark.parametrize("stride,groups,dilation", [
    ((1, 1, 1), 1, (1, 1, 1)),
    ((1, 2, 2), 1, (1, 1, 1)),
    ((2, 1, 1), 1, (1, 1, 1)),
    ((1, 1, 1), 2, (1, 2, 2)),
])
def test_conv3d_kt1_multiframe_native_conv2d_matches_ref(stride, groups, dilation):
    from _patches import conv_im2col_mps as CM
    g = torch.Generator().manual_seed(99)
    Cin, Cout = 16, 24
    x = torch.randn(2, Cin, 5, 16, 16, generator=g).to("mps", torch.bfloat16)
    w = (torch.randn(Cout, Cin // groups, 1, 3, 3, generator=g) * 0.2).to("mps", torch.bfloat16)
    b = (torch.randn(Cout, generator=g) * 0.1).to("mps", torch.bfloat16)
    padding = (0, 1, 1)

    ref = F.conv3d(x.float().cpu(), w.float().cpu(), b.float().cpu(), stride=stride, padding=padding, dilation=dilation, groups=groups)
    got = CM._kt1_conv3d(x, w, b, stride, padding, dilation, groups)
    assert got is not None and got.shape == ref.shape
    assert _err(got, ref) < 0.01


# ===========================================================================
# Step 6: Krea2 native scale + skip_write, H3 _mod_gate + DiTBlock, LTX2, Wan VAE
# ===========================================================================

@requires_mps
def test_krea2_native_bf16_scale_and_write_out_false():
    km = _import_comfy("comfy.ldm.krea2.model")
    from _patches import krea2_mps as K
    for c in (km.RMSNorm, km.SwiGLU, km.Attention, km.SingleStreamBlock, km.LastLayer):
        K._orig.setdefault(c.__name__, c.forward)
    assert K._verify()

    g = torch.Generator().manual_seed(11)
    norm = km.RMSNorm(256)
    norm.scale = nn.Parameter((torch.randn(256, generator=g) * 0.2).to("mps", torch.bfloat16))
    x = torch.randn(2, 9, 256, generator=g).to("mps", torch.bfloat16)
    sc = (torch.randn(2, 1, 256, generator=g) * 0.1).to("mps", torch.bfloat16)
    sh = (torch.randn(2, 1, 256, generator=g) * 0.1).to("mps", torch.bfloat16)

    ref = (1.0 + sc.float()) * K._orig["RMSNorm"](norm, x).float() + sh.float()
    got = K._norm_mod(x, norm, sc, sh)
    assert _err(got, ref) < 0.01

    o1, (_, q1, s1) = K._norm_mod_q_run(x, norm, sc, sh, True, write_out=True)
    _, (_, q2, s2) = K._norm_mod_q_run(x, norm, sc, sh, True, write_out=False)
    assert torch.equal(q1, q2) and torch.equal(s1, s2)
    assert _err(o1, ref) < 0.01


@requires_mps
def test_minimax_h3_mod_gate_and_dit_block_norm_mod_seg_q():
    hm = _import_comfy("comfy.ldm.minimax.model")
    import comfy.ops
    import comfy.quant_ops
    from _patches import minimax_h3_mps as H
    from _patches import int8_linear_kernel_mps as I

    H._orig.setdefault("rms_rope_split_half_", comfy.quant_ops.ck.rms_rope_split_half_)
    H._orig.setdefault("_mod_scale_shift", hm._mod_scale_shift)
    H._orig.setdefault("_mod_gate", hm._mod_gate)
    H._orig.setdefault("swiglu", comfy.ops.INPUT_ACT_EAGER["swiglu"])
    H._orig.setdefault("MLP", hm.MLP.forward)
    assert H._verify()

    g = torch.Generator().manual_seed(21)
    x = torch.randn(12, 256, generator=g).to("mps", torch.bfloat16)
    other = torch.randn(12, 256, generator=g).to("mps", torch.bfloat16)
    gate = (torch.randn(3, 256, generator=g) * 0.2).to("mps")
    idx = torch.tensor([0, 2, 1, 2, 0, 1], device="mps")
    segs = [(0, 6, 1), (6, 12, idx)]

    ref = H._orig["_mod_gate"](x.clone().float().cpu(), gate.cpu(), other.float().cpu(), [(0, 6, 1), (6, 12, idx.cpu())])
    got = H._mod_gate(x.clone(), gate, other, segs)
    assert _err(got, ref) < 0.01

    norm = nn.RMSNorm(256, eps=1e-6, device="mps", dtype=torch.bfloat16)
    norm.weight.data = (torch.randn(256, generator=g) * 0.3 + 1.0).to("mps", torch.bfloat16)
    sh = (torch.randn(3, 256, generator=g) * 0.2).to("mps")
    out, (_, q, s) = H._norm_mod_seg_q_run(x, norm, sh, gate, segs, True)
    if I._int8_ready():
        qr, sr = I._quantize_activation(out, True)
        assert torch.equal(q, qr) and torch.equal(s, sr)


@requires_mps
def test_ltx2_gate_heads_mul_q_and_rms_adaln_q_bit_exact():
    _import_comfy("comfy.ldm.lightricks.model")
    from _patches import ltx2_mps as L
    from _patches import int8_linear_kernel_mps as I
    assert L._verify()

    g = torch.Generator().manual_seed(33)
    B, T, H, Dh = 2, 7, 4, 64
    D = H * Dh
    out = torch.randn(B, T, D, generator=g).to("mps", torch.bfloat16)
    gl = torch.randn(B, T, H, generator=g).to("mps", torch.bfloat16)
    ref = (out.float().view(B, T, H, Dh) * (2.0 * torch.sigmoid(gl.float())).unsqueeze(-1)).view(B, T, D)

    for rot in (True, False):
        a, q1, s1 = L._gate_heads_mul_q(out, gl, H, Dh, rot, write_out=True)
        _, q2, s2 = L._gate_heads_mul_q(out, gl, H, Dh, rot, write_out=False)
        assert _err(a, ref) < 0.01
        assert torch.equal(q1, q2) and torch.equal(s1, s2)
        if I._int8_ready():
            qr, sr = I._quantize_activation(a.reshape(-1, D).contiguous(), rot)
            assert torch.equal(q1, qr) and torch.equal(s1, sr)

    x = torch.randn(B, T, D, generator=g).to("mps", torch.bfloat16)
    sc = (torch.randn(B, 1, D, generator=g) * 0.2).to("mps", torch.bfloat16)
    sh = (torch.randn(B, 1, D, generator=g) * 0.2).to("mps", torch.bfloat16)
    ref_ada = F.rms_norm(x.float(), (D,), None, 1e-6) * (1.0 + sc.float()) + sh.float()
    for rot in (True, False):
        ao, (_, q1, s1) = L._rms_adaln_q_run(x, sc, sh, rot)
        assert _err(ao, ref_ada) < 0.01
        if I._int8_ready():
            qr, sr = I._quantize_activation(ao.reshape(-1, D).contiguous(), rot)
            assert torch.equal(q1, qr) and torch.equal(s1, sr)


@requires_mps
def test_wan_vae_norm_empty_tensor_and_native_bf16_params():
    wv = _import_comfy("comfy.ldm.wan.vae")
    from _patches import wan_vae_norm_mps as WN
    WN._orig_forward = wv.RMS_norm.forward
    assert WN._verify()

    norm = wv.RMS_norm(64, images=False, bias=True).to("mps", torch.bfloat16)
    empty = torch.empty(0, 64, 2, 4, 4, device="mps", dtype=torch.bfloat16)
    out_empty = WN._forward(norm, empty)
    assert out_empty.shape == empty.shape

    g = torch.Generator().manual_seed(55)
    x = torch.randn(1, 64, 2, 8, 8, generator=g).to("mps", torch.bfloat16)
    ref = WN._orig_forward(norm, x)
    got = WN._forward(norm, x)
    assert _err(got, ref) < 0.01
