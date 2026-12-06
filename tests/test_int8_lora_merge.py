"""Unit and MPS numerical tests for _patches/int8_lora_merge_mps.py.

Pure correctness and dispatch verification — no timing or benchmarking.
"""

from __future__ import annotations

import os
import sys

import pytest
import torch
import torch.nn as nn

from conftest import requires_mps

COMFY = os.environ.get(
    "ASFP8_COMFY_PATH",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")),
)


def _import_comfy():
    if COMFY not in sys.path:
        sys.path.insert(0, COMFY)
    try:
        import comfy.options
        comfy.options.enable_args_parsing(False)
        import comfy.model_patcher  # noqa: F401
        import comfy.ops  # noqa: F401
    except Exception as e:
        pytest.skip(f"ComfyUI not importable: {e!r}")


@requires_mps
def test_int8_lora_merge_install_and_verify():
    _import_comfy()
    from _patches import int8_lora_merge_mps as M

    M.install()
    assert M._installed is True
    assert M._ready() is True
    # Idempotent re-install
    M.install()
    assert M._installed is True


@requires_mps
@pytest.mark.parametrize(
    "N,K,ranks,convrot,strength_models",
    [
        (128, 512, [4], True, [1.0]),               # Krea 2 rank-4 ConvRot (NSG=8)
        (64, 6144, [4], True, [1.0]),               # Krea 2 exact width K=6144 (NSG=8)
        (32, 16384, [4], True, [1.0]),              # Krea 2 exact wide down-proj K=16384 (NSG=16)
        (64, 512, [4, 16], True, [0.9, 0.8]),       # Stacked LoRAs + strength_model != 1.0
        (64, 516, [8], False, [1.0]),               # Non-ConvRot non-256 K (NSG=8)
        (32, 518, [4], False, [1.0]),               # Non-ConvRot non-4 K (2-pass fallback)
        (32, 512, [40, 32], True, [1.0, 1.0]),      # High stacked rank R=72 > 64 (add_delta path)
        (2048, 2560, [40, 32], True, [1.0, 1.0]),   # Multi-chunk high rank (> 16 MiB delta cap)
    ],
)
def test_try_fast_int8_lora_merge_numerics(N, K, ranks, convrot, strength_models):
    _import_comfy()
    from comfy.quant_ops import QuantizedTensor
    from comfy.weight_adapter.lora import LoRAAdapter
    from comfy_kitchen.tensor.int8_utils import _build_hadamard, _rotate_weight
    from _patches import int8_lora_merge_mps as M

    M.install()
    assert M._ready() is True

    dev = torch.device("mps")
    g = torch.Generator().manual_seed(1234 + N + K)
    w_base_bf16 = (torch.randn(N, K, generator=g) * 0.25).to(torch.bfloat16)
    qt = QuantizedTensor.from_float(
        w_base_bf16.to(dev),
        "TensorWiseINT8Layout",
        per_channel=True,
        convrot=convrot,
        convrot_groupsize=256,
    )

    # Exact FP32 reference starting from the quantized base weight
    H = _build_hadamard(256, device="cpu", dtype=torch.float32)
    if convrot:
        ref_w = _rotate_weight(qt._qdata.cpu().float() * qt._params.scale.cpu().float(), H, 256)
    else:
        ref_w = qt._qdata.cpu().float() * qt._params.scale.cpu().float()

    patches = []
    for r, sm in zip(ranks, strength_models):
        up = (torch.randn(N, r, generator=g) * 0.05).to(torch.bfloat16)
        down = (torch.randn(r, K, generator=g) * 0.05).to(torch.bfloat16)
        alpha = float(r)
        strength = 0.75
        adapter = LoRAAdapter(set(), (up, down, alpha, None, None, None))
        patches.append((strength, adapter, sm, None, None))
        ref_w = ref_w * sm + (strength * (alpha / r)) * (up.float() @ down.float())

    # Deterministic (seed=0) AND high-bit CRC32 stochastic seed (> 0x7FFFFFFF)
    for seed in (0, 0xDEADBEEF):
        merged = M.try_fast_int8_lora_merge(qt, patches, "diffusion_model.blocks.0.attn.wo.weight", dev, seed=seed)
        assert merged is not None
        assert isinstance(merged, QuantizedTensor)
        assert merged._layout_cls == "TensorWiseINT8Layout"
        assert merged._params.convrot is convrot
        assert merged._params.orig_dtype == torch.bfloat16
        assert merged._qdata.device.type == "mps" and merged._qdata.dtype == torch.int8
        assert merged._params.scale.shape == (N, 1)

        if convrot:
            got_w = _rotate_weight(merged._qdata.cpu().float() * merged._params.scale.cpu().float(), H, 256)
        else:
            got_w = merged._qdata.cpu().float() * merged._params.scale.cpu().float()

        rel_err = ((got_w - ref_w).norm() / ref_w.norm()).item()
        assert rel_err < 0.02, f"Merge rel err too high ({rel_err:.4g}) for {(N, K, ranks, convrot, seed)}"


@requires_mps
def test_model_patcher_end_to_end_krea2_style_lora_and_unpatch(monkeypatch):
    """End-to-end ModelPatcher.patch_model / unpatch_model / return_weight test on INT8 ConvRot Linear."""
    _import_comfy()
    import comfy.lora
    import comfy.model_patcher as mp
    import comfy.ops
    from comfy.quant_ops import QuantizedTensor
    from comfy.weight_adapter.lora import LoRAAdapter
    from _patches import int8_linear_kernel_mps as I
    from _patches import int8_lora_merge_mps as M

    I.install()
    M.install()
    assert M._ready() is True

    dev = torch.device("mps")
    torch.manual_seed(77)
    N, K = 512, 512

    mp_ops = comfy.ops.mixed_precision_ops(
        quant_config={"format": "int8_tensorwise"},
        compute_dtype=torch.bfloat16,
        full_precision_mm=False,
        disabled=["int8_tensorwise"],
    )

    class _ToyKrea(nn.Module):
        def __init__(self):
            super().__init__()
            self.diffusion_model = nn.Module()
            self.diffusion_model.proj = mp_ops.Linear(K, N, bias=False, device="cpu", dtype=torch.bfloat16)
            self.device = torch.device("cpu")
            self.model_loaded_weight_memory = 0
            self.model_offload_buffer_memory = 0
            self.model_lowvram = False
            self.lowvram_patch_counter = 0
            self.current_weight_patches_uuid = None

        def forward(self, x):
            return self.diffusion_model.proj(x)

    model = _ToyKrea()
    w0 = (torch.randn(N, K) * 0.25).to(torch.bfloat16)
    qt0 = QuantizedTensor.from_float(w0.to(dev), "TensorWiseINT8Layout", per_channel=True, convrot=True, convrot_groupsize=256)
    model.diffusion_model.proj.layout_type = "TensorWiseINT8Layout"
    model.diffusion_model.proj.quant_format = "int8_tensorwise"
    model.diffusion_model.proj.weight = nn.Parameter(qt0, requires_grad=False)
    orig_param = model.diffusion_model.proj.weight
    orig_q_cpu = qt0._qdata.cpu().clone()
    orig_s_cpu = qt0._params.scale.cpu().clone()

    patcher = mp.ModelPatcher(model, load_device=dev, offload_device=torch.device("cpu"))
    up = (torch.randn(N, 4) * 0.08).to(torch.bfloat16)
    down = (torch.randn(4, K) * 0.08).to(torch.bfloat16)
    adapter = LoRAAdapter(set(), (up, down, 4.0, None, None, None))
    patcher.add_patches({"diffusion_model.proj.weight": adapter}, strength_patch=0.8)

    # Spy on comfy.lora.calculate_weight: MUST NOT be called for plain INT8 ConvRot LoRA!
    calc_calls = []
    orig_calc = comfy.lora.calculate_weight
    monkeypatch.setattr(comfy.lora, "calculate_weight", lambda *a, **k: (calc_calls.append(1), orig_calc(*a, **k))[1])

    # 1. return_weight=True does not mutate op.weight or self.backup
    ret_w = patcher.patch_weight_to_device("diffusion_model.proj.weight", device_to=dev, return_weight=True)
    assert isinstance(ret_w, QuantizedTensor) and ret_w._params.convrot is True
    assert "diffusion_model.proj.weight" not in patcher.backup
    assert model.diffusion_model.proj.weight is orig_param

    # 2. Full patch_model uses the fast algebraic Metal merge
    patcher.patch_model(device_to=dev)
    assert calc_calls == [], f"Expected 0 stock calculate_weight calls, got {len(calc_calls)}"
    w_patched = model.diffusion_model.proj.weight
    assert isinstance(w_patched, QuantizedTensor)
    assert w_patched._layout_cls == "TensorWiseINT8Layout"
    assert w_patched._params.convrot is True
    assert w_patched._qdata.device.type == "mps"

    x = torch.randn(2, 16, K, device=dev, dtype=torch.bfloat16)
    if I._int8_ready():
        assert I._kernel_params(model.diffusion_model.proj, x) is not None

    ref_w = qt0.dequantize().float() + 0.8 * (up.to(dev).float() @ down.to(dev).float())
    ref_out = torch.nn.functional.linear(x.float(), ref_w).cpu()
    got_out = model(x).cpu().float()
    rel_err = ((got_out - ref_out).norm() / ref_out.norm()).item()
    assert rel_err < 0.025, f"Patched INT8 ConvRot forward rel err too high: {rel_err:.4g}"

    # 3. unpatch_model restores exact original INT8 weights from backup
    patcher.unpatch_model(device_to=torch.device("cpu"), unpatch_weights=True)
    w_restored = model.diffusion_model.proj.weight
    assert isinstance(w_restored, QuantizedTensor)
    assert torch.equal(w_restored._qdata.cpu(), orig_q_cpu)
    assert torch.equal(w_restored._params.scale.cpu(), orig_s_cpu)


@requires_mps
def test_comfy_kitchen_fwht_dequant_and_quant_mps():
    """Verify patched comfy_kitchen ConvRot dequant/quant FWHT shaders (used for DoRA/LoHa/diff fallback)."""
    _import_comfy()
    from comfy_kitchen.registry import registry
    from comfy_kitchen.tensor.int8_utils import _build_hadamard, _rotate_weight
    from _patches import int8_lora_merge_mps as M

    M.install()
    assert M._ready() is True

    dev = torch.device("mps")
    H = _build_hadamard(256, device="cpu", dtype=torch.float32)
    g = torch.Generator().manual_seed(99)

    dq_fn = registry.get_implementation("dequantize_int8_convrot_weight", kwargs={})
    dq_dt_fn = registry.get_implementation("dequantize_int8_convrot_weight_dtype", kwargs={})
    q_fn = registry.get_implementation("quantize_int8_convrot_weight", kwargs={})

    # Cover NSG=8 (K=512), NSG=16 (K=8448), and 2-pass fallback (K=16640)
    for N, K in ((32, 512), (8, 8448), (4, 16640)):
        q = torch.randint(-127, 128, (N, K), generator=g, dtype=torch.int8)
        s = (torch.rand(N, 1, generator=g) * 0.05 + 1e-3).float()
        ref = _rotate_weight(q.float() * s, H, 256)

        got_f32 = dq_fn(q.to(dev), s.to(dev), 256).cpu()
        assert ((got_f32 - ref).norm() / ref.norm()).item() < 1e-4

        got_bf16 = dq_dt_fn(q.to(dev), s.to(dev), 256, 2).cpu().float()
        assert ((got_bf16 - ref).norm() / ref.norm()).item() < 0.01

        q_out, s_out = q_fn(ref.to(torch.bfloat16).to(dev), 256, stochastic_rounding=0)
        recon = _rotate_weight(q_out.cpu().float() * s_out.cpu().float(), H, 256)
        assert ((recon - ref).norm() / ref.norm()).item() < 0.02

        # Stochastic rounding with non-zero CRC32 seed
        q_sr, s_sr = q_fn(ref.to(torch.bfloat16).to(dev), 256, stochastic_rounding=0xCAFEBABE)
        recon_sr = _rotate_weight(q_sr.cpu().float() * s_sr.cpu().float(), H, 256)
        assert ((recon_sr - ref).norm() / ref.norm()).item() < 0.025


@requires_mps
def test_non_plain_patch_falls_back_cleanly(monkeypatch):
    """Non-plain patches (e.g. dense diff or offset) must return None from try_fast_int8_lora_merge
    and succeed via ComfyUI's stock patch_weight_to_device (which still uses FWHT kernels)."""
    _import_comfy()
    import comfy.lora
    import comfy.model_patcher as mp
    import comfy.ops
    from comfy.quant_ops import QuantizedTensor
    from _patches import int8_lora_merge_mps as M

    M.install()
    dev = torch.device("mps")
    N, K = 256, 256

    mp_ops = comfy.ops.mixed_precision_ops(
        quant_config={"format": "int8_tensorwise"},
        compute_dtype=torch.bfloat16,
        full_precision_mm=False,
        disabled=["int8_tensorwise"],
    )
    lin = mp_ops.Linear(K, N, bias=False, device="cpu", dtype=torch.bfloat16)
    qt = QuantizedTensor.from_float(torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.2,
                                    "TensorWiseINT8Layout", per_channel=True, convrot=True, convrot_groupsize=256)
    lin.layout_type = "TensorWiseINT8Layout"
    lin.weight = nn.Parameter(qt, requires_grad=False)

    diff = torch.randn(N, K, dtype=torch.bfloat16) * 0.05
    assert M.try_fast_int8_lora_merge(qt, [(1.0, ("diff", (diff,)), 1.0, None, None)], "lin.weight", dev, seed=1) is None

    m = nn.Module()
    m.lin = lin
    m.device = torch.device("cpu")
    m.model_loaded_weight_memory = 0
    m.model_offload_buffer_memory = 0
    m.model_lowvram = False
    m.lowvram_patch_counter = 0
    m.current_weight_patches_uuid = None

    patcher = mp.ModelPatcher(m, load_device=dev, offload_device=torch.device("cpu"))
    patcher.add_patches({"lin.weight": ("diff", (diff,))}, strength_patch=0.5)
    calc_calls = []
    orig_calc = comfy.lora.calculate_weight
    monkeypatch.setattr(comfy.lora, "calculate_weight", lambda *a, **k: (calc_calls.append(1), orig_calc(*a, **k))[1])

    patcher.patch_weight_to_device("lin.weight", device_to=dev)
    assert len(calc_calls) == 1
    assert isinstance(m.lin.weight, QuantizedTensor) and m.lin.weight._params.convrot is True
    ref = qt.dequantize().cpu().float() + 0.5 * diff.float()
    got = m.lin.weight.dequantize().cpu().float()
    assert ((got - ref).norm() / ref.norm()).item() < 0.025
