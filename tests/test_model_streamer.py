"""Unit and MPS integration tests for the Apple Silicon SSD Model Streamer (new in 2.0).

Pure functional, numerical, and policy verification — no timing or benchmarking.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import gc
import importlib
import json
import os
import struct
import sys
import tempfile
import threading
import types
import weakref

import pytest
import torch
import torch.nn as nn

from conftest import requires_mps

COMFY = os.environ.get(
    "ASFP8_COMFY_PATH",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")),
)

_GIB = 1024 ** 3


def _import_comfy():
    if COMFY not in sys.path:
        sys.path.insert(0, COMFY)
    try:
        import comfy.options
        comfy.options.enable_args_parsing(False)
        import comfy.sd  # noqa: F401
    except Exception as e:
        pytest.skip(f"ComfyUI not importable: {e!r}")


_TORCH_TO_ST_DTYPE = {
    torch.float32: "F32",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.int8: "I8",
    torch.uint8: "U8",
    torch.int32: "I32",
    torch.int64: "I64",
}
if hasattr(torch, "float8_e4m3fn"):
    _TORCH_TO_ST_DTYPE[torch.float8_e4m3fn] = "F8_E4M3"
if hasattr(torch, "float8_e5m2"):
    _TORCH_TO_ST_DTYPE[torch.float8_e5m2] = "F8_E5M2"


def _write_safetensors(path: str, tensors: dict[str, torch.Tensor], metadata: dict[str, str] | None = None) -> None:
    header: dict[str, object] = {}
    if metadata:
        header["__metadata__"] = dict(metadata)
    chunks: list[bytes] = []
    offset = 0
    for name, tensor in tensors.items():
        t = tensor.detach().to(device="cpu").contiguous()
        raw = t.reshape(-1).view(torch.uint8).numpy().tobytes() if t.numel() > 0 else b""
        nbytes = len(raw)
        header[name] = {
            "dtype": _TORCH_TO_ST_DTYPE[t.dtype],
            "shape": list(t.shape),
            "data_offsets": [offset, offset + nbytes],
        }
        chunks.append(raw)
        offset += nbytes
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for chunk in chunks:
            f.write(chunk)


def _make_toy_transformer(vocab: int, dim: int, hidden: int, num_blocks: int, dtype=torch.bfloat16):
    import comfy.ops

    class _ToyBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = comfy.ops.manual_cast.LayerNorm(dim, dtype=dtype)
            self.fc1 = comfy.ops.manual_cast.Linear(dim, hidden, bias=True, dtype=dtype)
            self.fc2 = comfy.ops.manual_cast.Linear(hidden, dim, bias=True, dtype=dtype)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.norm(x)
            h = torch.nn.functional.gelu(self.fc1(h))
            return x + self.fc2(h)

    class _ToyTransformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = comfy.ops.manual_cast.Embedding(vocab, dim, dtype=dtype)
            self.blocks = nn.ModuleList([_ToyBlock() for _ in range(num_blocks)])
            self.head = comfy.ops.manual_cast.Linear(dim, dim, bias=True, dtype=dtype)

        def forward(self, token_ids: torch.Tensor, skip_block: int | None = None, fail_at_block: int | None = None) -> torch.Tensor:
            x = self.embed(token_ids)
            for idx, blk in enumerate(self.blocks):
                if skip_block is not None and idx == skip_block:
                    continue
                if fail_at_block is not None and idx == fail_at_block:
                    raise RuntimeError("Simulated interrupt mid-block")
                x = blk(x)
            return self.head(x)

    return _ToyTransformer()


def _build_toy_ckpt(tmpdir: str, dtype=torch.bfloat16, large_embed: bool = True):
    torch.manual_seed(123)
    vocab = 9000 if large_embed else 256
    dim, hidden, num_blocks = 512, 1024, 4
    ref = _make_toy_transformer(vocab, dim, hidden, num_blocks, dtype=dtype)
    for p in ref.parameters():
        p.requires_grad_(False)
        p.normal_(mean=0.0, std=0.02)
    path = os.path.join(tmpdir, "toy_model.safetensors")
    _write_safetensors(path, {k: v.detach().cpu() for k, v in ref.state_dict().items()})
    return ref, path, vocab, dim, hidden, num_blocks


# ===========================================================================
# 1. Version & Policy Tests (RAM ceiling, Model + LoRA thresholds & budgeting)
# ===========================================================================

def test_version_is_2_0():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    toml_text = open(os.path.join(root, "pyproject.toml"), encoding="utf-8").read()
    assert 'version = "2.0.9"' in toml_text
    init_text = open(os.path.join(root, "__init__.py"), encoding="utf-8").read()
    assert '__version__ = "2.0.9"' in init_text


def test_auto_thresholds_active_on_every_mac_size():
    from _patches.model_streamer.policy import DEFAULT_MAX_AUTO_RAM_GB, compute_auto_thresholds

    assert DEFAULT_MAX_AUTO_RAM_GB is None
    for ram in (8.0, 16.0, 18.0, 24.0, 32.0, 36.0, 48.0, 64.0, 96.0, 128.0, 192.0, 256.0, 512.0):
        th = compute_auto_thresholds(ram)
        assert th.auto_active is True, f"Expected auto_active=True on {ram} GB"
        assert th.diffusion_index_gb <= th.diffusion_stream_gb
        assert th.clip_stream_gb >= 4.8
        # an explicit ceiling (AS_STREAM_MAX_RAM_GB) still limits it to smaller Macs
        assert compute_auto_thresholds(ram, max_auto_ram_gb=48.5).auto_active is (ram <= 48.5)
        assert compute_auto_thresholds(ram, max_auto_ram_gb=0).auto_active is True
        assert compute_auto_thresholds(ram, max_auto_ram_gb=48.5, force_enable=True).auto_active is True
        assert compute_auto_thresholds(ram, force_enable=False).auto_active is False

    # Concrete 48 GB model classification:
    # Krea 2 (12.9 GB) & Qwen3-VL-4B (4.8 GB) stay native; H3 (21.0 GB + 0.6 GB LoRA),
    # LTX 2.5 (21.5 GB), Qwen3-VL-32B (15.7 GB), and Gemma4-12B (15.4 GB) stream.
    th48 = compute_auto_thresholds(48.0)
    assert 12.9 < th48.diffusion_index_gb < th48.diffusion_stream_gb < 21.0
    assert 12.9 + 1.5 < th48.diffusion_stream_gb
    assert 4.8 < th48.clip_stream_gb < 15.4
    assert 5.2 < th48.clip_stream_gb < 15.7

    # Concrete 36 GB borderline Krea 2 + LoRA case:
    # Krea 2 alone (12.9 GB) is indexed (>= 11.0) and below stream threshold (13.7),
    # while Krea 2 + 1.0 GB LoRA (13.9 GB) crosses the stream threshold!
    th36 = compute_auto_thresholds(36.0)
    assert th36.diffusion_index_gb <= 12.9 < th36.diffusion_stream_gb <= 12.9 + 1.0


def test_memory_budget_scales_with_model_lora_and_ram():
    from _patches.model_streamer.policy import plan_memory_budget

    # Case 1: H3 int8 (21 GB) + 0.6 GB bypass LoRA on 32 GB Mac -> streams overflow, reserves OS+act+LoRA
    p32 = plan_memory_budget(
        model_bytes=int(21.0 * _GIB),
        lora_bytes=int(0.6 * _GIB),
        bypass_lora_bytes=int(0.6 * _GIB),
        total_ram_bytes=32 * _GIB,
        available_ram_bytes=25 * _GIB,
        mps_recommended_max=24 * _GIB,
        mps_driver_bytes=1 * _GIB,
        mps_allocator_limit=int(24 * 1.1 * _GIB),
        arena_bytes=int(1.3 * _GIB),
        role="diffusion",
    )
    assert p32.should_stream is True
    assert p32.os_reserve_bytes == int(3.2 * _GIB)
    assert p32.activation_reserve_bytes > int(3.0 * _GIB)
    assert p32.lora_reserve_bytes >= int(0.6 * _GIB)
    assert p32.pin_free_reserve_bytes > p32.runtime_min_free_bytes
    assert 0 < p32.max_resident_bytes < int(21.0 * _GIB)
    assert p32.recommended_slots == 2

    # Case 2: Adding a larger bypass LoRA reduces max_resident_bytes and raises lora_reserve_bytes
    p32_big_lora = plan_memory_budget(
        model_bytes=int(21.0 * _GIB),
        lora_bytes=int(2.5 * _GIB),
        bypass_lora_bytes=int(2.5 * _GIB),
        total_ram_bytes=32 * _GIB,
        available_ram_bytes=25 * _GIB,
        mps_recommended_max=24 * _GIB,
        mps_driver_bytes=1 * _GIB,
        mps_allocator_limit=int(24 * 1.1 * _GIB),
        arena_bytes=int(1.3 * _GIB),
        role="diffusion",
    )
    assert p32_big_lora.lora_reserve_bytes > p32.lora_reserve_bytes
    assert p32_big_lora.max_resident_bytes < p32.max_resident_bytes

    # Case 3: H3 BF16 (42 GB) on 48 GB Mac -> streams with substantial activation reserve
    p48_bf16 = plan_memory_budget(
        model_bytes=int(42.0 * _GIB),
        lora_bytes=int(0.6 * _GIB),
        bypass_lora_bytes=int(0.6 * _GIB),
        total_ram_bytes=48 * _GIB,
        available_ram_bytes=38 * _GIB,
        mps_recommended_max=36 * _GIB,
        mps_driver_bytes=1 * _GIB,
        mps_allocator_limit=int(36 * 1.1 * _GIB),
        arena_bytes=int(2.5 * _GIB),
        role="diffusion",
    )
    assert p48_bf16.should_stream is True
    assert p48_bf16.activation_reserve_bytes > p32.activation_reserve_bytes
    assert int(15 * _GIB) < p48_bf16.max_resident_bytes < int(25 * _GIB)

    # Case 4: 16 GB Mac automatically picks 1 buffer slot to minimize peak arena RAM
    p16 = plan_memory_budget(
        model_bytes=int(12.9 * _GIB),
        lora_bytes=int(0.5 * _GIB),
        bypass_lora_bytes=0,
        total_ram_bytes=16 * _GIB,
        available_ram_bytes=11 * _GIB,
        mps_recommended_max=int(10.7 * _GIB),
        mps_driver_bytes=int(0.5 * _GIB),
        mps_allocator_limit=int(10.7 * 1.1 * _GIB),
        arena_bytes=int(0.8 * _GIB),
        role="diffusion",
    )
    assert p16.should_stream is True
    assert p16.recommended_slots == 1

    # Case 5: CLIP role with requested_resident_gb=0.0 always streams with 0 resident bytes
    p_clip = plan_memory_budget(
        model_bytes=int(15.7 * _GIB),
        lora_bytes=0,
        bypass_lora_bytes=0,
        total_ram_bytes=48 * _GIB,
        available_ram_bytes=38 * _GIB,
        mps_recommended_max=36 * _GIB,
        mps_driver_bytes=1 * _GIB,
        mps_allocator_limit=int(36 * 1.1 * _GIB),
        arena_bytes=int(1.0 * _GIB),
        role="clip",
        requested_resident_gb=0.0,
    )
    assert p_clip.should_stream is True and p_clip.max_resident_bytes == 0


def test_estimate_attached_lora_bytes_merged_bypass_and_stacked():
    _import_comfy()
    from comfy.weight_adapter import BypassInjectionManager
    from comfy.weight_adapter.lora import LoRAAdapter
    from _patches.model_streamer.policy import estimate_attached_lora_bytes
    import nodes_lora

    # 1. Standard merged patches
    up1 = torch.randn(256, 16, dtype=torch.bfloat16)
    down1 = torch.randn(16, 256, dtype=torch.bfloat16)
    ad1 = LoRAAdapter(set(), (up1, down1, 16.0, None, None, None))
    diff_t = torch.randn(128, 128, dtype=torch.float16)

    # 2. Chained BypassForwardHook injections (via nodes_lora._stacked)
    up2 = torch.randn(256, 8, dtype=torch.float32)
    down2 = torch.randn(8, 256, dtype=torch.float32)
    up3 = torch.randn(256, 8, dtype=torch.float32)
    down3 = torch.randn(8, 256, dtype=torch.float32)
    lin = nn.Linear(256, 256)
    m2 = BypassInjectionManager()
    m2.add_adapter("weight", LoRAAdapter(set(), (up2, down2, None, None, None, None)), 1.0)
    m2._get_module_by_key = lambda model, key: lin
    m3 = BypassInjectionManager()
    m3.add_adapter("weight", LoRAAdapter(set(), (up3, down3, None, None, None, None)), 0.5)
    m3._get_module_by_key = lambda model, key: lin
    stacked = nodes_lora._stacked(m2.create_injections(lin), m3.create_injections(lin))

    fake_patcher = types.SimpleNamespace(
        patches={
            "blocks.0.fc1.weight": [(1.0, ad1, 1.0, None, None)],
            "blocks.0.fc2.weight": [(1.0, ("diff", (diff_t,)), 1.0, None, None)],
        },
        injections={"bypass_lora": [stacked]},
        weight_wrapper_patches={},
        hook_patches={},
    )
    total, merged, bypass = estimate_attached_lora_bytes(fake_patcher)
    want_merged = up1.nbytes + down1.nbytes + diff_t.nbytes
    want_bypass = up2.nbytes + down2.nbytes + up3.nbytes + down3.nbytes
    assert merged == want_merged
    assert bypass == want_bypass
    assert total == want_merged + want_bypass


# ===========================================================================
# 2. Disk I/O Tests
# ===========================================================================

def test_disk_io_header_meta_pread_and_row_gather():
    from _patches.model_streamer import disk_io

    torch.manual_seed(42)
    big_a = torch.randn((512, 512), dtype=torch.bfloat16)
    big_b = torch.randn((256, 768), dtype=torch.float32)
    small_bias = torch.randn((512,), dtype=torch.bfloat16)
    inv_freq = torch.arange(32, dtype=torch.float32)
    embed_tbl = torch.randn((2048, 256), dtype=torch.bfloat16)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "test.safetensors")
        _write_safetensors(
            path,
            {
                "blocks.0.fc1.weight": big_a,
                "blocks.0.fc2.weight": big_b,
                "blocks.0.fc1.bias": small_bias,
                "rope.inv_freq": inv_freq,
                "embed.weight": embed_tbl,
            },
            metadata={"format": "pt", "test_tokenizer_json": "{}"},
        )
        pool = disk_io.DirectFilePool(nocache=True)
        try:
            sd, meta, _ = disk_io.load_meta_state_dict(path, file_pool=pool, small_tensor_max_bytes=256 * 1024)
            assert meta["test_tokenizer_json"] == "{}"
            assert sd["blocks.0.fc1.weight"].is_meta and sd["blocks.0.fc2.weight"].is_meta and sd["embed.weight"].is_meta
            assert not sd["blocks.0.fc1.bias"].is_meta and torch.equal(sd["blocks.0.fc1.bias"], small_bias)
            assert not sd["rope.inv_freq"].is_meta and torch.equal(sd["rope.inv_freq"], inv_freq)

            ds_a = getattr(sd["blocks.0.fc1.weight"].untyped_storage(), "_apple_ssd_slice")
            ds_b = getattr(sd["blocks.0.fc2.weight"].untyped_storage(), "_apple_ssd_slice")
            buf = torch.empty((ds_a.nbytes + ds_b.nbytes,), dtype=torch.uint8)
            with ThreadPoolExecutor(max_workers=2) as ex:
                pool.read_batch(
                    [
                        (ds_a.path, ds_a.offset, buf.data_ptr(), ds_a.nbytes),
                        (ds_b.path, ds_b.offset, buf.data_ptr() + ds_a.nbytes, ds_b.nbytes),
                    ],
                    executor=ex,
                )
            assert torch.equal(buf[: ds_a.nbytes].view(torch.bfloat16).view(big_a.shape), big_a)
            assert torch.equal(buf[ds_a.nbytes :].view(torch.float32).view(big_b.shape), big_b)

            ds_emb = getattr(sd["embed.weight"].untyped_storage(), "_apple_ssd_slice")
            idx = torch.tensor([[5, 1024, 5, 2047, 0, 1024]], dtype=torch.long)
            assert torch.equal(pool.read_embedding_rows(ds_emb, idx), torch.nn.functional.embedding(idx, embed_tbl))
        finally:
            pool.close()


def test_failed_read_batch_drains_other_writers(monkeypatch):
    """After read_batch raises, the caller may immediately reuse the destination."""
    from _patches.model_streamer import disk_io

    pool = disk_io.DirectFilePool(nocache=False)
    started, finished = threading.Event(), threading.Event()
    release = threading.Event()

    def fake_read(fd, ptr, nbytes, offset):
        if offset == 0:
            assert started.wait(5)
            raise OSError("synthetic read failure")
        started.set()
        release.wait(0.1)
        finished.set()

    monkeypatch.setattr(pool, "get_fd", lambda path: 1)
    monkeypatch.setattr(disk_io, "pread_into_ptr", fake_read)
    with ThreadPoolExecutor(max_workers=2) as executor:
        try:
            with pytest.raises(OSError, match="synthetic read failure"):
                pool.read_batch([("fake", 0, 0, 2)], executor, chunk_bytes=1)
            assert finished.is_set()
        finally:
            release.set()


def test_disk_io_multithreaded_chunked_unaligned_pread():
    from _patches.model_streamer import disk_io

    torch.manual_seed(77)
    big = torch.randint(0, 255, (10 * 1024 * 1024 + 137,), dtype=torch.uint8)
    pad = torch.tensor([1, 2, 3], dtype=torch.uint8)
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "chunked.safetensors")
        _write_safetensors(path, {"pad": pad, "big": big})
        pool = disk_io.DirectFilePool(nocache=True)
        try:
            sd, _, _ = disk_io.load_meta_state_dict(path, file_pool=pool, small_tensor_max_bytes=1024)
            ds = getattr(sd["big"].untyped_storage(), "_apple_ssd_slice")
            assert ds.offset % 4096 != 0
            out = torch.empty((ds.nbytes,), dtype=torch.uint8)
            with ThreadPoolExecutor(max_workers=4) as ex:
                pool.read_batch([(ds.path, ds.offset, out.data_ptr(), ds.nbytes)], executor=ex, chunk_bytes=2 * 1024 * 1024)
            assert torch.equal(out, big)
        finally:
            pool.close()


# ===========================================================================
# 3. Core StreamingEngine, Patcher, Quant, and Fast-Free Tests
# ===========================================================================

def _run_streaming_equivalence(device: torch.device, async_prefetch: bool, slots: int):
    _import_comfy()
    from _patches.model_streamer import disk_io, streamer

    dtype = torch.bfloat16 if device.type == "mps" else torch.float32
    with tempfile.TemporaryDirectory() as tmpdir:
        ref, path, vocab, dim, hidden, num_blocks = _build_toy_ckpt(tmpdir, dtype=dtype)
        ref = ref.to(device=device)
        tokens = torch.tensor([[3, 42, 42, 8191, 17]], dtype=torch.long, device=device)
        ref_out = ref(tokens).detach().cpu()

        stream_model = _make_toy_transformer(vocab, dim, hidden, num_blocks, dtype=dtype)
        pool = disk_io.DirectFilePool(nocache=True)
        sd, _, _ = disk_io.load_meta_state_dict(path, file_pool=pool, small_tensor_max_bytes=64 * 1024)
        slices = streamer.snapshot_disk_slices(sd)
        stream_model.load_state_dict(sd, strict=True, assign=True)
        bindings = streamer.collect_disk_bindings(stream_model, slices, key_prefix="")

        cfg = streamer.StreamConfig(
            resident_cache_gb=0.0,
            min_free_ram_gb=1.0,
            async_prefetch=async_prefetch,
            io_threads=2,
            mps_buffer_slots=slots,
            use_nocache=True,
            unload_other_models=False,
        )
        engine = streamer.StreamingEngine(stream_model, bindings, pool, cfg, default_compute_dtype=dtype)
        try:
            assert len(engine.all_groups) == num_blocks
            assert len(engine.row_gather_embeddings) == 1
            engine.activate(device=device)
            assert torch.equal(stream_model(tokens).detach().cpu(), ref_out)
            assert torch.equal(stream_model(tokens).detach().cpu(), ref_out)

            ref_skip = ref(tokens, skip_block=1).detach().cpu()
            assert torch.equal(stream_model(tokens, skip_block=1).detach().cpu(), ref_skip)

            with pytest.raises(RuntimeError):
                stream_model(tokens, fail_at_block=2)
            engine.cleanup_after_run()
            assert torch.equal(stream_model(tokens).detach().cpu(), ref_out)

            engine.deactivate(release_arena=True)
            assert engine._arena.allocated_bytes() == 0
            for b in bindings:
                p = b.module._buffers[b.param_name] if b.is_buffer else b.module._parameters[b.param_name]
                assert p.is_meta
        finally:
            engine.shutdown()


@pytest.mark.parametrize("async_prefetch,slots", [(True, 2), (True, 1)])
def test_cpu_streaming_equivalence(async_prefetch, slots):
    _run_streaming_equivalence(torch.device("cpu"), async_prefetch=async_prefetch, slots=slots)


@requires_mps
@pytest.mark.parametrize("async_prefetch,slots", [(True, 2), (False, 1)])
def test_mps_streaming_equivalence(async_prefetch, slots):
    _run_streaming_equivalence(torch.device("mps"), async_prefetch=async_prefetch, slots=slots)


@requires_mps
def test_mps_auto_resident_and_pressure_demotion():
    _import_comfy()
    from _patches.model_streamer import disk_io, streamer

    device = torch.device("mps")
    with tempfile.TemporaryDirectory() as tmpdir:
        ref, path, vocab, dim, hidden, num_blocks = _build_toy_ckpt(tmpdir, dtype=torch.bfloat16)
        ref = ref.to(device=device)
        tokens = torch.tensor([[1, 2, 3, 4]], dtype=torch.long, device=device)
        ref_out = ref(tokens).detach().cpu()

        stream_model = _make_toy_transformer(vocab, dim, hidden, num_blocks, dtype=torch.bfloat16)
        pool = disk_io.DirectFilePool(nocache=True)
        sd, _, _ = disk_io.load_meta_state_dict(path, file_pool=pool, small_tensor_max_bytes=64 * 1024)
        slices = streamer.snapshot_disk_slices(sd)
        stream_model.load_state_dict(sd, strict=True, assign=True)
        bindings = streamer.collect_disk_bindings(stream_model, slices, key_prefix="")

        cfg = streamer.StreamConfig(resident_cache_gb=-1.0, async_prefetch=True, mps_buffer_slots=2)
        engine = streamer.StreamingEngine(stream_model, bindings, pool, cfg, default_compute_dtype=torch.bfloat16)
        try:
            engine.activate(device=device)
            assert len(engine._resident_groups) == num_blocks
            assert engine._arena.allocated_bytes() == 0
            assert torch.equal(stream_model(tokens).detach().cpu(), ref_out)

            freed = engine._demote_resident_groups(10 ** 12)
            assert freed > 0 and len(engine._resident_groups) == 0
            assert torch.equal(stream_model(tokens).detach().cpu(), ref_out)
        finally:
            engine.shutdown()


@requires_mps
def test_mps_krea2_int8_convrot_lora_stays_quantized_resident_and_hooked_streamed(monkeypatch):
    """Regression test for the Krea 2 + LoRA slowdown fix:
      1. Resident INT8 ConvRot blocks with a standard LoRAAdapter merge on MPS and
         re-quantize back to TensorWiseINT8Layout (1x RAM, convrot=True, int8 kernel active).
      2. Streamed INT8 ConvRot blocks with a plain LoRAAdapter attach zero-requant additive
         forward hooks instead of running per-step dequant + up@down + requant.
      3. Demoting a resident LoRA block seamlessly attaches the streamed LoRA hook.
    """
    _import_comfy()
    import comfy.ops
    from comfy.quant_ops import QuantizedTensor, TensorWiseINT8Layout
    from comfy.weight_adapter.lora import LoRAAdapter
    from _patches import int8_linear_kernel_mps as I
    from _patches.model_streamer import disk_io, streamer

    device = torch.device("mps")
    torch.manual_seed(2026)
    dim, hidden = 512, 1024

    mp_ops = comfy.ops.mixed_precision_ops(
        quant_config={"format": "int8_tensorwise"},
        compute_dtype=torch.bfloat16,
        full_precision_mm=False,
        disabled=["int8_tensorwise"],
    )

    class _Int8Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList([
                nn.Sequential(mp_ops.Linear(dim, hidden), nn.SiLU(), mp_ops.Linear(hidden, dim))
                for _ in range(2)
            ])

        def forward(self, x):
            for b in self.blocks:
                x = x + b(x)
            return x

    raw_sd: dict[str, torch.Tensor] = {}
    q_meta = torch.tensor(
        list(json.dumps({"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}).encode("utf-8")),
        dtype=torch.uint8,
    )
    patches = {}
    base_weights_bf16 = {}
    lora_deltas_bf16 = {}

    for i in range(2):
        for layer_idx, (out_f, in_f) in ((0, (hidden, dim)), (2, (dim, hidden))):
            prefix = f"blocks.{i}.{layer_idx}"
            w_bf16 = (torch.randn((out_f, in_f), dtype=torch.bfloat16) * 0.04)
            qdata, qparams = TensorWiseINT8Layout.quantize(
                w_bf16, is_weight=True, per_channel=True, convrot=True, convrot_groupsize=256
            )
            raw_sd[f"{prefix}.weight"] = qdata
            raw_sd[f"{prefix}.weight_scale"] = qparams.scale
            raw_sd[f"{prefix}.bias"] = torch.randn((out_f,), dtype=torch.bfloat16) * 0.01
            raw_sd[f"{prefix}.comfy_quant"] = q_meta

            qt_cpu = QuantizedTensor(qdata, "TensorWiseINT8Layout", qparams)
            base_weights_bf16[f"{prefix}.weight"] = qt_cpu.dequantize().to(torch.bfloat16)

            rank = 16
            up = torch.randn((out_f, rank), dtype=torch.bfloat16) * 0.03
            down = torch.randn((rank, in_f), dtype=torch.bfloat16) * 0.03
            alpha = 16.0
            strength = 0.8
            ad = LoRAAdapter(set(), (up, down, alpha, None, None, None))
            patches[f"{prefix}.weight"] = [(strength, ad, 1.0, None, None)]
            lora_deltas_bf16[f"{prefix}.weight"] = (strength * (alpha / rank)) * (up.float() @ down.float())

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "krea2_int8_lora.safetensors")
        _write_safetensors(path, raw_sd)

        x = torch.randn((2, 8, dim), dtype=torch.bfloat16, device=device)

        # Reference output: exact base_dequant + lora_delta in float32
        ref_x = x.float().cpu()
        for i in range(2):
            w0 = base_weights_bf16[f"blocks.{i}.0.weight"].float() + lora_deltas_bf16[f"blocks.{i}.0.weight"]
            b0 = raw_sd[f"blocks.{i}.0.bias"].float()
            w2 = base_weights_bf16[f"blocks.{i}.2.weight"].float() + lora_deltas_bf16[f"blocks.{i}.2.weight"]
            b2 = raw_sd[f"blocks.{i}.2.bias"].float()
            h = torch.nn.functional.silu(torch.nn.functional.linear(ref_x, w0, b0))
            ref_x = ref_x + torch.nn.functional.linear(h, w2, b2)

        def _make_net_and_engine(resident_gb: float):
            net = _Int8Net()
            pool = disk_io.DirectFilePool(nocache=True)
            sd, _, _ = disk_io.load_meta_state_dict(path, file_pool=pool, small_tensor_max_bytes=64 * 1024)
            slices = streamer.snapshot_disk_slices(sd)
            saved = streamer._set_mixed_precision_device(net, None)
            try:
                net.load_state_dict(sd, strict=True, assign=True)
            finally:
                streamer._restore_mixed_precision_device(saved, fallback_device=torch.device("cpu"))
            bindings = streamer.collect_disk_bindings(net, slices, key_prefix="")
            cfg = streamer.StreamConfig(resident_cache_gb=resident_gb, async_prefetch=True, mps_buffer_slots=2)
            eng = streamer.StreamingEngine(net, bindings, pool, cfg, default_compute_dtype=torch.bfloat16)
            return net, eng

        # --- Subtest A: Resident mode ---
        net_res, eng_res = _make_net_and_engine(resident_gb=-1.0)
        try:
            eng_res.activate(device=device, patches=patches)
            assert len(eng_res._resident_groups) == 2
            assert len(eng_res._lora_hooks) == 0
            # Every patched weight MUST stay INT8 ConvRot QuantizedTensor on MPS (NOT plain 2x BF16!)
            for blk in net_res.blocks:
                for layer in (blk[0], blk[2]):
                    w = layer.weight
                    assert isinstance(w, QuantizedTensor), f"Expected QuantizedTensor, got {type(w)}"
                    assert w._layout_cls == "TensorWiseINT8Layout"
                    assert w._params.convrot is True
                    assert w._qdata.dtype == torch.int8 and w._qdata.device.type == "mps"
            # Verify int8_linear_kernel_mps accepts the re-quantized resident weight!
            if I._int8_ready():
                assert I._kernel_params(net_res.blocks[0][0], x) is not None

            out_res = net_res(x).detach().cpu().float()
            rel_err_res = ((out_res - ref_x).norm() / ref_x.norm()).item()
            assert rel_err_res < 0.03, f"Resident INT8+LoRA rel err too high: {rel_err_res}"

            # --- Subtest C: Demote resident -> streamed mid-run ---
            freed = eng_res._demote_resident_groups(10 ** 12)
            assert freed > 0 and len(eng_res._resident_groups) == 0
            assert len(eng_res._lora_hooks) == 4  # 2 blocks x 2 linear layers
            out_demoted = net_res(x).detach().cpu().float()
            rel_err_dem = ((out_demoted - ref_x).norm() / ref_x.norm()).item()
            assert rel_err_dem < 0.02, f"Demoted INT8+LoRA rel err too high: {rel_err_dem}"
        finally:
            eng_res.shutdown()

        # --- Subtest B: Streamed mode (resident_cache_gb=0.0) ---
        net_str, eng_str = _make_net_and_engine(resident_gb=0.0)
        try:
            eng_str.activate(device=device, patches=patches)
            assert len(eng_str._resident_groups) == 0
            assert len(eng_str._lora_hooks) == 4
            assert len(eng_str._streamed_lora_hook_keys) == 4
            assert getattr(net_str.blocks[0][0], "comfy_force_forward", False) is True

            # Spy on comfy.lora.calculate_weight: MUST NOT be called per step on streamed plain LoRAs!
            calc_calls = []
            orig_calc = streamer.comfy.lora.calculate_weight
            monkeypatch.setattr(streamer.comfy.lora, "calculate_weight", lambda *a, **k: (calc_calls.append(1), orig_calc(*a, **k))[1])

            out_str = net_str(x).detach().cpu().float()
            assert calc_calls == [], f"Expected 0 per-step calculate_weight merges, got {len(calc_calls)}"
            rel_err_str = ((out_str - ref_x).norm() / ref_x.norm()).item()
            assert rel_err_str < 0.02, f"Streamed INT8+LoRA hook rel err too high: {rel_err_str}"
            eng_str.deactivate(release_arena=True)
            assert not getattr(net_str.blocks[0][0], "comfy_force_forward", False)
        finally:
            eng_str.shutdown()


@requires_mps
def test_mps_nvfp4_and_int8_row_gather_embedding():
    _import_comfy()
    import comfy.ops
    from comfy.quant_ops import QuantizedTensor, TensorCoreNVFP4Layout
    from _patches.model_streamer import disk_io, streamer

    if not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("float8_e4m3fn required")

    device = torch.device("mps")
    torch.manual_seed(11)
    vocab, dim, hidden = 17000, 512, 1024

    mp_ops = comfy.ops.mixed_precision_ops(
        quant_config={"format": "nvfp4"},
        compute_dtype=torch.bfloat16,
        full_precision_mm=True,
        disabled=["nvfp4", "int8_tensorwise"],
    )

    class _NVFP4Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = mp_ops.Embedding(vocab, dim, dtype=torch.bfloat16)
            self.blocks = nn.ModuleList([mp_ops.Linear(dim, hidden), mp_ops.Linear(hidden, dim)])

        def forward(self, idx):
            x = self.embed(idx, out_dtype=torch.bfloat16)
            return self.blocks[1](torch.nn.functional.gelu(self.blocks[0](x)))

    emb_w = torch.randn((vocab, dim), dtype=torch.bfloat16) * 0.05
    row_scale = (emb_w.abs().amax(dim=1, keepdim=True).float() / 127.0).clamp(min=1e-6)
    emb_q = torch.clamp(torch.round(emb_w.float() / row_scale), -127, 127).to(torch.int8)

    w0 = torch.randn((hidden, dim), dtype=torch.bfloat16) * 0.05
    q0, p0 = TensorCoreNVFP4Layout.quantize(w0)
    b0 = torch.randn((hidden,), dtype=torch.bfloat16) * 0.01
    w1 = torch.randn((dim, hidden), dtype=torch.bfloat16) * 0.05
    q1, p1 = TensorCoreNVFP4Layout.quantize(w1)
    b1 = torch.randn((dim,), dtype=torch.bfloat16) * 0.01

    raw_sd = {
        "embed.weight": emb_q,
        "embed.weight_scale": row_scale,
        "embed.comfy_quant": torch.tensor(list(json.dumps({"format": "int8_tensorwise"}).encode("utf-8")), dtype=torch.uint8),
        "blocks.0.weight": q0,
        "blocks.0.weight_scale": p0.block_scale,
        "blocks.0.weight_scale_2": p0.scale,
        "blocks.0.bias": b0,
        "blocks.0.comfy_quant": torch.tensor(list(json.dumps({"format": "nvfp4"}).encode("utf-8")), dtype=torch.uint8),
        "blocks.1.weight": q1,
        "blocks.1.weight_scale": p1.block_scale,
        "blocks.1.weight_scale_2": p1.scale,
        "blocks.1.bias": b1,
        "blocks.1.comfy_quant": torch.tensor(list(json.dumps({"format": "nvfp4"}).encode("utf-8")), dtype=torch.uint8),
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "nvfp4_int8_emb.safetensors")
        _write_safetensors(path, raw_sd)

        idx = torch.tensor([[5, 16999, 5, 1024]], dtype=torch.long, device=device)
        ref_emb = (emb_q[idx.cpu()].float() * row_scale[idx.cpu()]).to(device=device, dtype=torch.bfloat16)
        w0_dq = QuantizedTensor(q0, "TensorCoreNVFP4Layout", p0).dequantize().to(device=device, dtype=torch.bfloat16)
        w1_dq = QuantizedTensor(q1, "TensorCoreNVFP4Layout", p1).dequantize().to(device=device, dtype=torch.bfloat16)
        ref_out = torch.nn.functional.linear(
            torch.nn.functional.gelu(torch.nn.functional.linear(ref_emb, w0_dq, b0.to(device))),
            w1_dq,
            b1.to(device),
        ).detach().cpu()

        stream_net = _NVFP4Net()
        pool = disk_io.DirectFilePool(nocache=True)
        sd, _, _ = disk_io.load_meta_state_dict(path, file_pool=pool, small_tensor_max_bytes=64 * 1024)
        slices = streamer.snapshot_disk_slices(sd)
        saved = streamer._set_mixed_precision_device(stream_net, None)
        try:
            stream_net.load_state_dict(sd, strict=True, assign=True)
        finally:
            streamer._restore_mixed_precision_device(saved, fallback_device=torch.device("cpu"))
        bindings = streamer.collect_disk_bindings(stream_net, slices, key_prefix="")
        cfg = streamer.StreamConfig(resident_cache_gb=0.0, async_prefetch=True, mps_buffer_slots=2)
        engine = streamer.StreamingEngine(stream_net, bindings, pool, cfg, default_compute_dtype=torch.bfloat16)
        try:
            assert len(engine.row_gather_embeddings) == 1
            engine.activate(device=device)
            out = stream_net(idx).detach().cpu()
            assert torch.allclose(out, ref_out, atol=1e-2, rtol=1e-2)
        finally:
            engine.shutdown()


@requires_mps
def test_streaming_model_patcher_bypass_lora_budget_and_fast_free():
    _import_comfy()
    import comfy.model_management
    from comfy.weight_adapter import BypassInjectionManager
    from comfy.weight_adapter.lora import LoRAAdapter
    from _patches import mps_fast_free as MFF
    from _patches.model_streamer import disk_io, streamer

    device = torch.device("mps")
    dtype = torch.bfloat16
    with tempfile.TemporaryDirectory() as tmpdir:
        ref, path, vocab, dim, hidden, num_blocks = _build_toy_ckpt(tmpdir, dtype=dtype, large_embed=False)
        stream_model = _make_toy_transformer(vocab, dim, hidden, num_blocks, dtype=dtype)
        pool = disk_io.DirectFilePool(nocache=True)
        sd, _, _ = disk_io.load_meta_state_dict(path, file_pool=pool, small_tensor_max_bytes=64 * 1024)
        slices = streamer.snapshot_disk_slices(sd)
        stream_model.load_state_dict(sd, strict=True, assign=True)
        bindings = streamer.collect_disk_bindings(stream_model, slices, key_prefix="")

        cfg = streamer.StreamConfig(resident_cache_gb=0.0, async_prefetch=True, mps_buffer_slots=2)
        engine = streamer.StreamingEngine(stream_model, bindings, pool, cfg, default_compute_dtype=dtype)
        patcher = streamer.StreamingModelPatcher(
            model=stream_model,
            load_device=device,
            offload_device=torch.device("cpu"),
            stream_engine=engine,
            stream_config=cfg,
        )
        try:
            # Attach a Bypass LoRA via injections and confirm lora_reserve_bytes accounts for it
            torch.manual_seed(55)
            up = torch.randn(hidden, 16, dtype=dtype) * 0.02
            down = torch.randn(16, dim, dtype=dtype) * 0.02
            mgr = BypassInjectionManager()
            mgr.add_adapter("weight", LoRAAdapter(set(), (up, down, 16.0, None, None, None)), 0.75)
            mgr._get_module_by_key = lambda m, k: stream_model.blocks[0].fc1
            cloned = patcher.clone()
            cloned.set_injections("bypass_lora", mgr.create_injections(stream_model))

            comfy.model_management.load_models_gpu([cloned])
            assert engine.last_budget_plan is not None
            assert engine.last_budget_plan.lora_reserve_bytes >= up.nbytes + down.nbytes

            tokens = torch.tensor([[1, 2, 3, 4]], dtype=torch.long, device=device)
            ref = ref.to(device)
            ref.blocks[0].fc1.weight.add_(0.75 * (up.to(device) @ down.to(device)))
            expected = ref(tokens).detach().cpu()
            actual = stream_model(tokens).detach().cpu()
            assert torch.allclose(actual, expected, atol=2e-2, rtol=2e-2)

            # Verify mps_fast_free._drop immediately releases the streaming arena!
            assert engine._arena.allocated_bytes() > 0
            assert MFF._drop(comfy.model_management) is True
            assert engine._arena.allocated_bytes() == 0
            MFF._dropped.clear()
        finally:
            comfy.model_management.unload_all_models()
            engine.shutdown()


def test_weakref_hook_gc_cleanup():
    _import_comfy()
    from _patches.model_streamer import disk_io, streamer

    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    dtype = torch.bfloat16 if device.type == "mps" else torch.float32
    with tempfile.TemporaryDirectory() as tmpdir:
        _, path, vocab, dim, hidden, num_blocks = _build_toy_ckpt(tmpdir, dtype=dtype, large_embed=False)
        m = _make_toy_transformer(vocab, dim, hidden, num_blocks, dtype=dtype)
        pool = disk_io.DirectFilePool(nocache=True)
        sd, _, _ = disk_io.load_meta_state_dict(path, file_pool=pool, small_tensor_max_bytes=64 * 1024)
        slices = streamer.snapshot_disk_slices(sd)
        m.load_state_dict(sd, strict=True, assign=True)
        bindings = streamer.collect_disk_bindings(m, slices, key_prefix="")
        cfg = streamer.StreamConfig(resident_cache_gb=0.0, async_prefetch=True, mps_buffer_slots=2)
        eng = streamer.StreamingEngine(m, bindings, pool, cfg, default_compute_dtype=dtype)
        eng.activate(device=device)
        eng_ref = weakref.ref(eng)
        del m, bindings, sd, slices, pool, eng
        gc.collect()
        assert eng_ref() is None


# ===========================================================================
# 4. Auto-Hook Patch (model_streamer_mps) & Node Registration Tests
# ===========================================================================

def test_model_streamer_mps_ram_gate_env_and_routing(monkeypatch, tmp_path):
    _import_comfy()
    import comfy.sd
    from _patches import model_streamer_mps as MS
    from _patches.model_streamer import loaders as L

    MS.uninstall()
    for k in list(os.environ):
        if k.startswith(("AS_STREAM_", "ASFP8_STREAM_")):
            monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(MS, "_CONFIG_PATH", str(tmp_path / "no_config.json"))
    monkeypatch.setattr(MS, "_config_cache_mtime", None)
    monkeypatch.setattr(MS, "_is_apple_silicon_mps", lambda: True)

    try:
        # 1. On 128 GB Mac: auto-streaming is ON by default with thresholds scaled to its RAM
        #    (only INT8 models of ~39 GB or more leave ComfyUI's loader); AS_STREAM_MAX_RAM_GB
        #    can still limit it to smaller Macs, and non-Apple-Silicon stays off.
        monkeypatch.setattr(MS.psutil, "virtual_memory", lambda: types.SimpleNamespace(total=128 * _GIB))
        s128 = MS.get_settings()
        assert s128.enabled is True and s128.max_ram_gb is None
        assert s128.threshold_gb == 48.6 and s128.index_threshold_gb == 38.9 and s128.clip_threshold_gb == 38.4
        monkeypatch.setenv("AS_STREAM_MAX_RAM_GB", "48")
        assert MS.get_settings().enabled is False
        assert MS.install() is False
        monkeypatch.setenv("AS_STREAM_ENABLE", "1")
        assert MS.get_settings().enabled is True
        monkeypatch.delenv("AS_STREAM_ENABLE")
        for no_cap in ("auto", "none", "0"):
            monkeypatch.setenv("AS_STREAM_MAX_RAM_GB", no_cap)
            assert MS.get_settings().max_ram_gb is None and MS.get_settings().enabled is True
        monkeypatch.delenv("AS_STREAM_MAX_RAM_GB")
        monkeypatch.setattr(MS, "_is_apple_silicon_mps", lambda: False)
        assert MS.get_settings().enabled is False
        monkeypatch.setattr(MS, "_is_apple_silicon_mps", lambda: True)

        # 2. On 48 GB Mac: auto-streaming is ON by default with H3-scale thresholds
        monkeypatch.setattr(MS.psutil, "virtual_memory", lambda: types.SimpleNamespace(total=48 * _GIB))
        s48 = MS.get_settings()
        assert s48.enabled is True
        assert s48.threshold_gb == 18.2
        assert s48.index_threshold_gb == 14.6
        assert s48.clip_threshold_gb == 14.4
        assert s48.min_free_ram_gb is None  # auto

        # 3. config.json + env precedence (AS_STREAM_* and ASFP8_STREAM_*)
        cfg_path = tmp_path / "config.json"
        cfg_path.write_text(json.dumps({"threshold_gb": 19.0, "min_free_ram_gb": 4.5}), encoding="utf-8")
        monkeypatch.setattr(MS, "_CONFIG_PATH", str(cfg_path))
        monkeypatch.setattr(MS, "_config_cache_mtime", None)
        s_cfg = MS.get_settings()
        assert s_cfg.threshold_gb == 19.0 and s_cfg.min_free_ram_gb == 4.5

        monkeypatch.setenv("ASFP8_STREAM_THRESHOLD_GB", "0.001")
        monkeypatch.setenv("AS_STREAM_ENABLE", "1")
        s_env = MS.get_settings()
        assert s_env.threshold_gb == 0.001 and s_env.index_threshold_gb == 0.001

        # 4. Routing: small -> orig, big INT8 -> streaming, big FP8/BF16/NVFP4/INT4 -> orig,
        #    FP8 model_options -> orig, legacy -> orig, bypass -> orig
        calls = {"orig_diff": [], "stream_diff": [], "orig_clip": [], "stream_clip": [], "orig_ckpt": [], "stream_ckpt": []}
        monkeypatch.setattr(comfy.sd, "load_diffusion_model", lambda p, **kw: calls["orig_diff"].append(p) or "ORIG_DIFF")
        monkeypatch.setattr(comfy.sd, "load_clip", lambda ps, **kw: calls["orig_clip"].append(ps) or "ORIG_CLIP")
        monkeypatch.setattr(comfy.sd, "load_checkpoint_guess_config", lambda p, **kw: calls["orig_ckpt"].append(p) or ("M", "C", "V", None))
        monkeypatch.setattr(MS, "load_streaming_diffusion_model", lambda **kw: calls["stream_diff"].append(kw) or "STREAM_DIFF")
        monkeypatch.setattr(MS, "load_streaming_clip", lambda **kw: calls["stream_clip"].append(kw) or "STREAM_CLIP")
        monkeypatch.setattr(MS, "load_streaming_checkpoint_full", lambda **kw: calls["stream_ckpt"].append(kw) or ("SM", "SC", "SV", None))

        assert MS.install() is True
        small_path = tmp_path / "small_int8.safetensors"
        big_int8_path = tmp_path / "big_int8.safetensors"
        big_fp8_path = tmp_path / "big_fp8.safetensors"
        big_bf16_path = tmp_path / "big_bf16.safetensors"
        big_nvfp4_path = tmp_path / "big_nvfp4.safetensors"
        big_w4a4_path = tmp_path / "big_w4a4.safetensors"
        small_connector_path = tmp_path / "small_connector_bf16.safetensors"
        legacy_path = tmp_path / "big.ckpt"

        def _cq(fmt, **extra):
            payload = {"format": fmt, **extra}
            return torch.tensor(list(json.dumps(payload).encode("utf-8")), dtype=torch.uint8)

        _write_safetensors(str(small_path), {
            "blocks.0.weight": torch.zeros((64, 64), dtype=torch.int8),
            "blocks.0.weight_scale": torch.ones((64, 1), dtype=torch.float32),
            "blocks.0.comfy_quant": _cq("int8_tensorwise", convrot=True, convrot_groupsize=256),
        })
        _write_safetensors(str(big_int8_path), {
            "blocks.0.weight": torch.zeros((2048, 1024), dtype=torch.int8),
            "blocks.0.weight_scale": torch.ones((2048, 1), dtype=torch.float32),
            "blocks.0.comfy_quant": _cq("int8_tensorwise", convrot=True, convrot_groupsize=256),
            "norm.weight": torch.ones((1024,), dtype=torch.bfloat16),
        })
        _write_safetensors(str(big_fp8_path), {
            "blocks.0.weight": torch.zeros((2048, 1024), dtype=torch.float8_e4m3fn),
            "blocks.0.weight_scale": torch.ones((), dtype=torch.float32),
            "blocks.0.comfy_quant": _cq("float8_e4m3fn"),
        })
        _write_safetensors(str(big_bf16_path), {
            "blocks.0.weight": torch.zeros((1024, 1024), dtype=torch.bfloat16),
        })
        _write_safetensors(str(big_nvfp4_path), {
            "blocks.0.weight": torch.zeros((2048, 1024), dtype=torch.uint8),
            "blocks.0.comfy_quant": _cq("nvfp4"),
        })
        _write_safetensors(str(big_w4a4_path), {
            "blocks.0.weight": torch.zeros((2048, 1024), dtype=torch.int8),
            "blocks.0.comfy_quant": _cq("convrot_w4a4"),
        })
        _write_safetensors(str(small_connector_path), {
            "connector.weight": torch.zeros((256, 256), dtype=torch.bfloat16),
        })
        legacy_path.write_bytes(b"\0" * (2 * 1024 * 1024))

        assert comfy.sd.load_diffusion_model(str(small_path)) == "ORIG_DIFF"
        assert comfy.sd.load_diffusion_model(str(legacy_path)) == "ORIG_DIFF"
        assert comfy.sd.load_diffusion_model(str(big_fp8_path)) == "ORIG_DIFF"
        assert comfy.sd.load_diffusion_model(str(big_bf16_path)) == "ORIG_DIFF"
        assert comfy.sd.load_diffusion_model(str(big_nvfp4_path)) == "ORIG_DIFF"
        assert comfy.sd.load_diffusion_model(str(big_w4a4_path)) == "ORIG_DIFF"
        # Explicit FP8 model_options must also stay off the streaming path
        assert comfy.sd.load_diffusion_model(str(big_int8_path), model_options={"dtype": torch.float8_e4m3fn}) == "ORIG_DIFF"
        assert comfy.sd.load_diffusion_model(str(big_int8_path), model_options={"fp8_optimizations": True}) == "ORIG_DIFF"

        assert comfy.sd.load_diffusion_model(str(big_int8_path), model_options={"dtype": torch.float16}) == "STREAM_DIFF"
        assert calls["stream_diff"][-1]["compute_dtype"] == "float16"
        assert calls["stream_diff"][-1]["config"].role == "diffusion"
        with L.bypass_auto_hooks():
            assert comfy.sd.load_diffusion_model(str(big_int8_path)) == "ORIG_DIFF"

        assert comfy.sd.load_clip([str(small_path)]) == "ORIG_CLIP"
        assert comfy.sd.load_clip([str(big_fp8_path)]) == "ORIG_CLIP"
        assert comfy.sd.load_clip([str(big_bf16_path)]) == "ORIG_CLIP"
        assert comfy.sd.load_clip([str(big_fp8_path), str(big_int8_path)]) == "ORIG_CLIP"
        assert comfy.sd.load_clip([str(big_bf16_path), str(big_int8_path)]) == "ORIG_CLIP"
        assert comfy.sd.load_clip([str(big_int8_path)]) == "STREAM_CLIP"
        assert comfy.sd.load_clip([str(big_int8_path), str(small_connector_path)]) == "STREAM_CLIP"
        assert calls["stream_clip"][-1]["config"].role == "clip"
        assert calls["stream_clip"][-1]["config"].resident_cache_gb == 0.0

        assert comfy.sd.load_checkpoint_guess_config(str(small_path)) == ("M", "C", "V", None)
        assert comfy.sd.load_checkpoint_guess_config(str(big_fp8_path)) == ("M", "C", "V", None)
        assert comfy.sd.load_checkpoint_guess_config(str(big_bf16_path)) == ("M", "C", "V", None)
        assert comfy.sd.load_checkpoint_guess_config(str(big_int8_path), output_clipvision=True) == ("SM", "SC", "SV", None)
        assert calls["stream_ckpt"][-1]["output_clipvision"] is True

        monkeypatch.setenv("AS_STREAM_ENABLE", "0")
        assert comfy.sd.load_diffusion_model(str(big_int8_path)) == "ORIG_DIFF"
    finally:
        MS.uninstall()


def test_int8_only_quant_classifier_and_explicit_loader_fallback(monkeypatch, tmp_path):
    """Verify header-only INT8 detection across every quantization format and explicit loader fallbacks."""
    _import_comfy()
    import comfy.sd
    from _patches.model_streamer import disk_io, loaders

    def _cq(fmt, **extra):
        return torch.tensor(list(json.dumps({"format": fmt, **extra}).encode("utf-8")), dtype=torch.uint8)

    # 1. ConvRot INT8 (.comfy_quant) + BF16 norm -> int8
    p_convrot = tmp_path / "convrot_int8.safetensors"
    _write_safetensors(str(p_convrot), {
        "blocks.0.weight": torch.zeros((64, 64), dtype=torch.int8),
        "blocks.0.weight_scale": torch.ones((64, 1), dtype=torch.float32),
        "blocks.0.comfy_quant": _cq("int8_tensorwise", convrot=True, convrot_groupsize=256),
        "norm.weight": torch.ones((64,), dtype=torch.bfloat16),
    })
    assert disk_io.classify_safetensors_quant_path(str(p_convrot)) == "int8"
    assert disk_io.is_int8_safetensors(str(p_convrot)) is True

    # 2. Metadata-only INT8 (_quantization_metadata) -> int8
    p_qmeta = tmp_path / "qmeta_int8.safetensors"
    _write_safetensors(
        str(p_qmeta),
        {
            "blocks.0.weight": torch.zeros((64, 64), dtype=torch.int8),
            "blocks.0.weight_scale": torch.ones((64, 1), dtype=torch.float32),
        },
        metadata={"_quantization_metadata": json.dumps({"format_version": "1.0", "layers": {"blocks.0": {"format": "int8_tensorwise"}}})},
    )
    assert disk_io.classify_safetensors_quant_path(str(p_qmeta)) == "int8"

    # 3. FP8 variants -> fp8 (rejected)
    p_fp8_cq = tmp_path / "fp8_cq.safetensors"
    _write_safetensors(str(p_fp8_cq), {
        "blocks.0.weight": torch.zeros((64, 64), dtype=torch.float8_e4m3fn),
        "blocks.0.comfy_quant": _cq("float8_e4m3fn"),
    })
    assert disk_io.classify_safetensors_quant_path(str(p_fp8_cq)) == "fp8"
    assert disk_io.is_int8_safetensors(str(p_fp8_cq)) is False

    p_fp8_legacy = tmp_path / "scaled_fp8.safetensors"
    _write_safetensors(str(p_fp8_legacy), {
        "scaled_fp8": torch.zeros((2,), dtype=torch.float32),
        "blocks.0.weight": torch.zeros((64, 64), dtype=torch.float8_e4m3fn),
    })
    assert disk_io.classify_safetensors_quant_path(str(p_fp8_legacy)) == "fp8"

    p_fp8_raw = tmp_path / "raw_fp8.safetensors"
    _write_safetensors(str(p_fp8_raw), {
        "blocks.0.weight": torch.zeros((64, 64), dtype=torch.float8_e5m2),
    })
    assert disk_io.classify_safetensors_quant_path(str(p_fp8_raw)) == "fp8"

    p_mixed_int8_fp8 = tmp_path / "mixed_int8_fp8.safetensors"
    _write_safetensors(str(p_mixed_int8_fp8), {
        "blocks.0.weight": torch.zeros((64, 64), dtype=torch.int8),
        "blocks.0.comfy_quant": _cq("int8_tensorwise"),
        "blocks.1.weight": torch.zeros((64, 64), dtype=torch.float8_e4m3fn),
        "blocks.1.comfy_quant": _cq("float8_e4m3fn"),
    })
    assert disk_io.classify_safetensors_quant_path(str(p_mixed_int8_fp8)) == "fp8"

    # 4. Non-INT8 quant formats (NVFP4, convrot_w4a4, asym_w4a8_int8) -> other_quant (rejected)
    for fmt, dtype in (("nvfp4", torch.uint8), ("convrot_w4a4", torch.int8), ("asym_w4a8_int8", torch.int8)):
        p_other = tmp_path / f"{fmt}.safetensors"
        _write_safetensors(str(p_other), {
            "blocks.0.weight": torch.zeros((64, 64), dtype=dtype),
            "blocks.0.comfy_quant": _cq(fmt),
        })
        assert disk_io.classify_safetensors_quant_path(str(p_other)) == "other_quant"
        assert disk_io.is_int8_safetensors(str(p_other)) is False

    # 5. Plain unquantized BF16 -> unquantized (rejected)
    p_bf16 = tmp_path / "plain_bf16.safetensors"
    _write_safetensors(str(p_bf16), {"blocks.0.weight": torch.zeros((64, 64), dtype=torch.bfloat16)})
    assert disk_io.classify_safetensors_quant_path(str(p_bf16)) == "unquantized"
    assert disk_io.is_int8_safetensors(str(p_bf16)) is False

    # 6. Explicit streaming loaders ALSO fall back to standard comfy.sd.load_* for FP8/BF16/other!
    fallbacks = []
    monkeypatch.setattr(comfy.sd, "load_diffusion_model", lambda p, **kw: fallbacks.append(("diff", p)) or "STD_DIFF")
    monkeypatch.setattr(comfy.sd, "load_clip", lambda **kw: fallbacks.append(("clip", kw["ckpt_paths"])) or "STD_CLIP")
    monkeypatch.setattr(comfy.sd, "load_checkpoint_guess_config", lambda p, **kw: fallbacks.append(("ckpt", p)) or ("M", "C", "V", None))

    assert loaders.load_streaming_diffusion_model(str(p_fp8_cq)) == "STD_DIFF"
    assert loaders.load_streaming_diffusion_model(str(p_bf16)) == "STD_DIFF"
    assert loaders.load_streaming_clip([str(p_fp8_cq)]) == "STD_CLIP"
    assert loaders.load_streaming_clip([str(p_bf16)]) == "STD_CLIP"
    assert loaders.load_streaming_checkpoint_full(str(p_fp8_cq)) == ("M", "C", "V", None)
    assert loaders.load_streaming_checkpoint_full(str(p_bf16)) == ("M", "C", "V", None)
    assert len(fallbacks) == 6


def test_streamer_v3_nodes_and_lora_node_coexist():
    _import_comfy()
    import nodes_lora
    import nodes_streamer

    # Verify all 3 V3 streamer nodes produce valid schemas
    ids = []
    for cls in nodes_streamer.STREAMER_NODE_LIST:
        schema = cls.GET_SCHEMA()
        ids.append(schema.node_id)
        assert schema.display_name
        assert schema.category == "loaders/apple_silicon"
    assert ids == [
        "AppleSiliconSSDModelLoader",
        "AppleSiliconSSDCLIPLoader",
        "AppleSiliconSSDCheckpointLoader",
    ]
    # Verify non-overlapping NODE_CLASS_MAPPINGS with nodes_lora
    combined = {**nodes_lora.NODE_CLASS_MAPPINGS, **nodes_streamer.NODE_CLASS_MAPPINGS}
    assert "LoraLoaderBypassModelOnlyOptional" in combined
    assert len(combined) == 4


def test_memory_pressure_guard_swap_growth_trigger(monkeypatch):
    from _patches.model_streamer import arena

    MIB = 1024 ** 2
    # 6 GiB free: above the 4 GiB runtime floor but below the 8 GiB pinning reserve, so swap
    # growth here is our own pressure (the ample-RAM case is checked at the end).
    state = {"swap": 1500 * MIB, "avail": 6 * _GIB, "driver": 16 * _GIB, "trims": 0, "trim_frees": 0}
    monkeypatch.setattr(arena.psutil, "swap_memory", lambda: types.SimpleNamespace(used=state["swap"]))
    monkeypatch.setattr(arena.psutil, "virtual_memory", lambda: types.SimpleNamespace(total=48 * _GIB, available=state["avail"]))

    def _fake_empty_cache(_dev):
        state["trims"] += 1
        state["driver"] = max(0, state["driver"] - state["trim_frees"])

    monkeypatch.setattr(arena, "empty_device_cache", _fake_empty_cache)
    guard = arena.MemoryPressureGuard(
        torch.device("mps"),
        min_free_ram_gb=4.0,
        pin_free_reserve_bytes=8 * _GIB,
        mps_trim_ceiling_bytes=32 * _GIB,
        mps_evict_ceiling_bytes=34 * _GIB,
        swap_trigger_bytes=256 * MIB,
    )
    monkeypatch.setattr(guard, "mps_memory_stats", lambda: (15 * _GIB, state["driver"], 36 * _GIB))

    # 1. Small background swap noise (< 256 MiB): no trim, no demotion, pinning allowed
    state["swap"] = 1650 * MIB
    assert guard.check_and_trim() == 0
    assert state["trims"] == 0
    state["avail"] = 20 * _GIB  # room above the 8 GiB pinning reserve
    assert guard.safe_resident_budget_bytes(-1.0, 0) > 0
    state["avail"] = 6 * _GIB

    # 2. Active swap growth (+400 MiB >= 256 MiB): stops pinning, trims MPS, requests >= 1 GiB demotion
    state["swap"] = 1900 * MIB
    assert guard.safe_resident_budget_bytes(-1.0, 0) == 0
    evict = guard.check_and_trim()
    assert state["trims"] == 1
    assert evict == _GIB  # max(2 * 400 MiB, 1 GiB)

    # 3. Watermark advanced: steady swap at 1900 MiB does NOT repeatedly demote
    assert guard.check_and_trim() == 0
    assert state["trims"] == 1

    # 4. Further swap growth (+600 MiB) where empty_device_cache frees >= 1.2 GiB of Metal cache cancels demotion
    state["trim_frees"] = 2 * _GIB
    state["swap"] = 2500 * MIB
    assert guard.check_and_trim() == 0
    assert state["trims"] == 2

    # 5. Swap drops back down -> watermark lowers cleanly
    state["trim_frees"] = 0
    state["swap"] = 1400 * MIB
    assert guard.check_and_trim() == 0
    assert guard._swap_watermark == 1400 * MIB
    state["swap"] = 2100 * MIB  # +700 MiB -> 2 * 700 MiB = 1400 MiB
    assert guard.check_and_trim() == 1400 * MIB

    # 6. Swap growth with RAM to spare (macOS paging out other apps): no trim, no demotion,
    #    pinning still allowed, and the watermark moves up so it is not counted again later
    state["avail"] = 20 * _GIB
    trims = state["trims"]
    state["swap"] = 4100 * MIB
    assert guard.check_and_trim() == 0
    assert state["trims"] == trims
    assert guard._swap_watermark == 4100 * MIB
    state["swap"] = 5100 * MIB
    assert guard.safe_resident_budget_bytes(-1.0, 0) > 0
    assert guard._swap_watermark == 5100 * MIB

    # 7. Once RAM is tight again, only growth past that new watermark counts
    state["avail"] = 6 * _GIB
    state["swap"] = 5200 * MIB
    assert guard.check_and_trim() == 0
    state["swap"] = 5500 * MIB  # +400 MiB -> max(800 MiB, 1 GiB)
    assert guard.check_and_trim() == _GIB


@requires_mps
def test_mps_mid_run_eviction_auto_reactivates():
    """If ComfyUI evicts a StreamingModelPatcher mid-sampling (e.g. during a preview decode),
    the next forward pass re-arms the streaming engine instead of crashing on meta tensors."""
    _import_comfy()
    import comfy.model_management as mm
    from _patches.model_streamer import disk_io, streamer

    device = torch.device("mps")
    with tempfile.TemporaryDirectory() as tmpdir:
        ref, path, vocab, dim, hidden, num_blocks = _build_toy_ckpt(tmpdir, dtype=torch.bfloat16)
        ref = ref.to(device=device)
        tokens = torch.tensor([[1, 2, 3, 4]], dtype=torch.long, device=device)
        ref_out = ref(tokens).detach().cpu()

        stream_model = _make_toy_transformer(vocab, dim, hidden, num_blocks, dtype=torch.bfloat16)
        pool = disk_io.DirectFilePool(nocache=True)
        sd, _, _ = disk_io.load_meta_state_dict(path, file_pool=pool, small_tensor_max_bytes=64 * 1024)
        slices = streamer.snapshot_disk_slices(sd)
        stream_model.load_state_dict(sd, strict=True, assign=True)
        bindings = streamer.collect_disk_bindings(stream_model, slices, key_prefix="")

        cfg = streamer.StreamConfig(resident_cache_gb=0.0, async_prefetch=True, mps_buffer_slots=2)
        engine = streamer.StreamingEngine(stream_model, bindings, pool, cfg, default_compute_dtype=torch.bfloat16)
        patcher = streamer.StreamingModelPatcher(
            model=stream_model,
            load_device=device,
            offload_device=torch.device("cpu"),
            stream_engine=engine,
            stream_config=cfg,
        )
        try:
            mm.load_models_gpu([patcher])
            assert engine.is_active
            assert torch.equal(stream_model(tokens).detach().cpu(), ref_out)

            # Simulate mid-sampling eviction by free_memory()
            patcher.unpatch_model(patcher.offload_device, unpatch_weights=True)
            assert not engine.is_active

            # Forward on the evicted model must auto-reactivate cleanly instead of raising meta-tensor errors
            out_after = stream_model(tokens).detach().cpu()
            assert engine.is_active
            assert torch.equal(out_after, ref_out)
        finally:
            mm.unload_all_models()
            engine.shutdown()


def test_taehv_preview_tiles_large_latents_on_mps(monkeypatch):
    """Large-canvas TAEHV/TAEH3 previews (> 128x128 latent) use decode_tiled on MPS."""
    _import_comfy()
    import latent_preview
    from _patches import model_streamer_mps

    calls = []

    class _FakeTAESD:
        device = torch.device("mps")

        def decode(self, samples):
            calls.append(("untiled", tuple(samples.shape)))
            return torch.zeros((1, 1, 8, 8, 3), dtype=torch.float32)

        def decode_tiled(self, samples, tile_x=None, tile_y=None, overlap=None):
            calls.append(("tiled", tuple(samples.shape), tile_x, tile_y, overlap))
            return torch.zeros((1, 1, 8, 8, 3), dtype=torch.float32)

    previewer = latent_preview.TAEHVPreviewerImpl(_FakeTAESD())
    monkeypatch.setattr(model_streamer_mps, "_orig_taehv_preview_decode", lambda self, x0: self.taesd.decode(x0[:1, :, :1]))

    # Small latent (128x128 = 2048x2048 px) stays untiled
    model_streamer_mps._patched_taehv_preview_decode(previewer, torch.zeros((1, 24, 1, 128, 128)))
    # Large latent (384x384 = 6144x6144 px) uses tiled decode
    img = model_streamer_mps._patched_taehv_preview_decode(previewer, torch.zeros((1, 24, 1, 384, 384)))

    assert calls[0] == ("untiled", (1, 24, 1, 128, 128))
    assert calls[1] == ("tiled", (1, 24, 1, 384, 384), 128, 128, 16)
    assert img.size == (8, 8)


def _fake_free_memory(nbytes):
    """Stand-in for comfy.model_management.get_free_memory reporting *nbytes* free."""
    def get_free_memory(dev=None, torch_free_too=False):
        return (nbytes, nbytes) if torch_free_too else nbytes
    return get_free_memory


def _toy_streaming_patcher(tmpdir, device, cfg):
    from _patches.model_streamer import disk_io, streamer

    ref, path, vocab, dim, hidden, num_blocks = _build_toy_ckpt(tmpdir, dtype=torch.bfloat16)
    stream_model = _make_toy_transformer(vocab, dim, hidden, num_blocks, dtype=torch.bfloat16)
    pool = disk_io.DirectFilePool(nocache=True)
    sd, _, _ = disk_io.load_meta_state_dict(path, file_pool=pool, small_tensor_max_bytes=64 * 1024)
    slices = streamer.snapshot_disk_slices(sd)
    stream_model.load_state_dict(sd, strict=True, assign=True)
    bindings = streamer.collect_disk_bindings(stream_model, slices, key_prefix="")
    engine = streamer.StreamingEngine(stream_model, bindings, pool, cfg, default_compute_dtype=torch.bfloat16)
    patcher = streamer.StreamingModelPatcher(
        model=stream_model,
        load_device=device,
        offload_device=torch.device("cpu"),
        stream_engine=engine,
        stream_config=cfg,
    )
    return ref, stream_model, engine, patcher, num_blocks


@requires_mps
@pytest.mark.parametrize("cap_blocks", [0, 2])
def test_mps_repeated_load_honors_resident_cap(tmp_path, cap_blocks):
    _import_comfy()
    import comfy.model_management as mm
    from _patches.model_streamer import streamer

    device = torch.device("mps")
    cfg = streamer.StreamConfig(unload_other_models=False)
    _, _, engine, patcher, _ = _toy_streaming_patcher(tmp_path, device, cfg)
    try:
        engine._plan_groups(device)
        block = engine.all_groups[0].device_bytes
        cfg.resident_cache_gb = cap_blocks * block / _GIB
        for _ in range(2):
            mm.load_models_gpu([patcher])
            assert len(engine._resident_groups) == cap_blocks
        if cap_blocks:
            patcher.partially_unload(patcher.offload_device, memory_to_free=block)
            assert patcher.partially_load(device, extra_memory=3 * block) == block
            assert len(engine._resident_groups) == cap_blocks
    finally:
        mm.unload_all_models()
        engine.shutdown()


def test_patched_embedding_residency_is_per_activation(tmp_path):
    _import_comfy()
    from _patches.model_streamer import disk_io, streamer

    device = torch.device("cpu")
    model = nn.Embedding(8193, 256)  # just above the 8 MiB row-gather threshold
    original = model.weight.detach()
    path = str(tmp_path / "embedding.safetensors")
    _write_safetensors(path, {"weight": original})
    pool = disk_io.DirectFilePool(nocache=False)
    sd, _, _ = disk_io.load_meta_state_dict(path, pool)
    slices = streamer.snapshot_disk_slices(sd)
    model.load_state_dict(sd, assign=True)
    bindings = streamer.collect_disk_bindings(model, slices)
    engine = streamer.StreamingEngine(model, bindings, pool, streamer.StreamConfig())
    patches = {"weight": [(1.0, (torch.ones_like(original),), 1.0, None, None)]}
    ids = torch.tensor([1, 3, 1])
    try:
        for active in (True, True, False):
            engine.activate(device, patches=patches if active else {})
            assert engine.resident_bytes() == (original.nbytes if active else 0)
            assert model.weight.is_meta == (not active)
            torch.testing.assert_close(model(ids), original[ids] + float(active))
            engine.deactivate()
            assert model.weight.is_meta
    finally:
        engine.shutdown()


@requires_mps
def test_mps_demoted_blocks_are_repinned_on_next_load():
    """Blocks ComfyUI demotes to make room for another model (a text encoder, a VAE decode)
    come back into memory at the next load_models_gpu(), instead of streaming from SSD on
    every later step until the model is unloaded."""
    _import_comfy()
    import comfy.model_management as mm
    from _patches.model_streamer import streamer

    device = torch.device("mps")
    cfg = streamer.StreamConfig(resident_cache_gb=-1.0, async_prefetch=True, mps_buffer_slots=2,
                                unload_other_models=False)
    with tempfile.TemporaryDirectory() as tmpdir:
        ref, stream_model, engine, patcher, num_blocks = _toy_streaming_patcher(tmpdir, device, cfg)
        tokens = torch.tensor([[1, 2, 3, 4]], dtype=torch.long, device=device)
        ref_out = ref.to(device)(tokens).detach().cpu()
        try:
            mm.load_models_gpu([patcher])
            assert len(engine._resident_groups) == num_blocks
            loaded_full = patcher.loaded_size()

            # what free_memory() does through LoadedModel.model_unload(memory_to_free)
            block = engine.all_groups[0].device_bytes
            freed = patcher.partially_unload(patcher.offload_device, memory_to_free=2 * block)
            assert freed >= 2 * block
            assert len(engine._resident_groups) == num_blocks - 2
            assert patcher.loaded_size() < loaded_full
            assert torch.equal(stream_model(tokens).detach().cpu(), ref_out)  # streamed meanwhile

            mm.load_models_gpu([patcher])  # next run: partially_load() on the loaded model
            assert len(engine._resident_groups) == num_blocks
            assert all(g.is_resident for g in engine.all_groups)
            assert engine._arena.allocated_bytes() == 0
            assert patcher.loaded_size() >= loaded_full - 2 * block
            engine._stats_blocks_streamed = 0
            assert torch.equal(stream_model(tokens).detach().cpu(), ref_out)
            assert engine._stats_blocks_streamed == 0

            # a limit from ComfyUI (extra_memory) caps how much is pinned back
            patcher.partially_unload(patcher.offload_device, memory_to_free=3 * block)
            assert patcher.partially_load(device, extra_memory=block + 1) == block
            assert len(engine._resident_groups) == num_blocks - 2
        finally:
            mm.unload_all_models()
            engine.shutdown()


@requires_mps
def test_streaming_load_keeps_models_from_the_same_load_batch(monkeypatch):
    """load_models_gpu() loads its batch in reverse and lists each model as loaded right away,
    so a ControlNet loaded just before the streaming model must survive its unload-others step."""
    _import_comfy()
    import comfy.model_management as mm
    import comfy.model_patcher
    from _patches import mps_orphan_gc
    from _patches.model_streamer import streamer

    device = torch.device("mps")
    cfg = streamer.StreamConfig(resident_cache_gb=-1.0, async_prefetch=True, mps_buffer_slots=2,
                                unload_other_models=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        _ref, _model, engine, patcher, _n = _toy_streaming_patcher(tmpdir, device, cfg)
        same_batch = comfy.model_patcher.ModelPatcher(nn.Linear(64, 64), load_device=device,
                                                      offload_device=torch.device("cpu"))
        stale = comfy.model_patcher.ModelPatcher(nn.Linear(64, 64), load_device=device,
                                                 offload_device=torch.device("cpu"))
        try:
            mm.load_models_gpu([stale])
            mm.load_models_gpu([same_batch])
            monkeypatch.setattr(mm, "get_free_memory", _fake_free_memory(0))  # short of memory
            monkeypatch.setattr(mps_orphan_gc._loading, "stack", [[patcher, same_batch]], raising=False)
            patcher._unload_other_loaded_models()
            loaded = [lm.model for lm in mm.current_loaded_models]
            assert any(m is same_batch for m in loaded)
            assert not any(m is stale for m in loaded)

            # with nothing in flight (e.g. a re-activation outside load_models_gpu) every other model goes
            monkeypatch.setattr(mps_orphan_gc._loading, "stack", [], raising=False)
            patcher._unload_other_loaded_models()
            assert not any(lm.model is same_batch for lm in mm.current_loaded_models)
        finally:
            mm.unload_all_models()
            engine.shutdown()


# ===========================================================================
# 5. Simulated Macs from 8 GB to 512 GB (auto-streaming is armed on all of them)
# ===========================================================================

# Real model sizes (GB) this pack is used with.
_KNOWN_DIFFUSION = {"MiniMax H3 DiT": 21.0, "LTX 2.5 DiT": 21.5, "Krea 2": 12.9}
_KNOWN_CLIP = {"Qwen3-VL-32B": 15.7, "Gemma 4 12B": 15.4, "Qwen3-VL-4B": 4.8}
_SIM_MAC_RAM_GB = (8, 16, 18, 24, 32, 36, 48, 64, 96, 128, 192, 256, 512)


def _sim_mps_limits(ram_gb):
    """Metal's recommended working set (about 2/3 of RAM on small Macs, 3/4 on large ones)
    and the allocator limit prestartup_script.py sets (1.1x of it)."""
    rec = int(ram_gb * (0.67 if ram_gb <= 36 else 0.75) * _GIB)
    return rec, int(rec * 1.1)


def test_policy_on_simulated_mac_sizes():
    """Every plan on every simulated Mac keeps its reserves, never plans past free RAM or the
    Metal limits, and on big Macs leaves the models this pack is used with on ComfyUI's loader."""
    from _patches.model_streamer.policy import compute_auto_thresholds, compute_reserves, plan_memory_budget

    prev = None
    for ram in _SIM_MAC_RAM_GB:
        th = compute_auto_thresholds(float(ram))
        assert th.auto_active is True
        if prev is not None:  # thresholds never shrink as RAM grows
            assert th.diffusion_stream_gb >= prev.diffusion_stream_gb
            assert th.diffusion_index_gb >= prev.diffusion_index_gb
            assert th.clip_stream_gb >= prev.clip_stream_gb
        prev = th

        indexed = {n for n, gb in _KNOWN_DIFFUSION.items() if gb >= th.diffusion_index_gb}
        clip_streamed = {n for n, gb in _KNOWN_CLIP.items() if gb >= th.clip_stream_gb}
        if ram >= 96:
            assert not indexed and not clip_streamed, f"{ram} GB: {indexed | clip_streamed} would leave ComfyUI's loader"
        elif ram == 64:
            assert indexed == {"MiniMax H3 DiT", "LTX 2.5 DiT"} and not clip_streamed
            assert all(_KNOWN_DIFFUSION[n] < th.diffusion_stream_gb for n in indexed)
        elif ram == 48:
            assert indexed == {"MiniMax H3 DiT", "LTX 2.5 DiT"}
            assert clip_streamed == {"Qwen3-VL-32B", "Gemma 4 12B"}
        elif ram <= 32:
            assert {"MiniMax H3 DiT", "LTX 2.5 DiT"} <= indexed
            assert {"Qwen3-VL-32B", "Gemma 4 12B"} <= clip_streamed

        R = ram * _GIB
        rec, alloc = _sim_mps_limits(ram)
        models = [(gb, "diffusion") for gb in (*_KNOWN_DIFFUSION.values(), 0.45 * ram, 0.9 * ram)]
        models += [(gb, "clip") for gb in (*_KNOWN_CLIP.values(), 0.35 * ram)]
        for model_gb, role in models:
            model_b = int(model_gb * _GIB)
            arena = 3 * (model_b // 48)  # one block in RAM + two MPS slots, 48-block model
            for avail_frac in (0.75, 0.45, 0.15):  # idle Mac, busy Mac, Mac already short of memory
                avail = int(R * avail_frac)
                for lora_gb, bypass in ((0.0, False), (0.6, True), (1.5, False)):
                    lora_b = int(lora_gb * _GIB)
                    plan = plan_memory_budget(
                        model_bytes=model_b, lora_bytes=lora_b, bypass_lora_bytes=lora_b if bypass else 0,
                        total_ram_bytes=R, available_ram_bytes=avail, mps_recommended_max=rec,
                        mps_driver_bytes=int(0.5 * _GIB), mps_allocator_limit=alloc, arena_bytes=arena, role=role,
                    )
                    where = f"{ram} GB Mac, {model_gb:.1f} GB {role}, {avail_frac:.0%} free, {lora_gb} GB LoRA"
                    reserves = compute_reserves(
                        model_bytes=model_b, lora_bytes=lora_b, bypass_lora_bytes=lora_b if bypass else 0,
                        total_ram_bytes=R, role=role,
                    )
                    assert reserves == (plan.os_reserve_bytes, plan.activation_reserve_bytes,
                                        plan.lora_reserve_bytes, plan.pin_free_reserve_bytes), where
                    assert 2 * _GIB <= plan.os_reserve_bytes <= 6 * _GIB, where
                    assert plan.os_reserve_bytes <= plan.pin_free_reserve_bytes <= max(int(0.45 * R), plan.os_reserve_bytes), where
                    assert plan.runtime_min_free_bytes == plan.os_reserve_bytes, where
                    assert plan.recommended_slots == (1 if ram <= 16.5 else 2), where
                    assert 0 < plan.mps_trim_ceiling_bytes < plan.mps_evict_ceiling_bytes <= min(rec, alloc), where
                    assert plan.max_resident_bytes >= 0, where
                    if plan.should_stream:
                        # pinned weights + buffers never planned past free RAM minus the reserves
                        assert plan.max_resident_bytes + plan.pin_free_reserve_bytes + arena <= max(
                            avail, plan.pin_free_reserve_bytes + arena), where
                        assert plan.max_resident_bytes < model_b, where
                    else:
                        assert model_b + plan.pin_free_reserve_bytes <= avail, where
                        assert model_b <= plan.max_resident_bytes, where
                    # and never past Metal's working set either
                    assert plan.max_resident_bytes <= plan.mps_trim_ceiling_bytes, where

        # On an idle big Mac, a model large enough to be indexed still loads fully resident.
        if ram >= 64:
            big = int(th.diffusion_index_gb * _GIB)
            p = plan_memory_budget(
                model_bytes=big, lora_bytes=0, bypass_lora_bytes=0, total_ram_bytes=R,
                available_ram_bytes=int(0.75 * R), mps_recommended_max=rec, mps_driver_bytes=int(0.5 * _GIB),
                mps_allocator_limit=alloc, arena_bytes=3 * (big // 48),
            )
            assert p.should_stream is False, f"{ram} GB Mac would stream a {th.diffusion_index_gb} GB model"

    # What the streaming patcher frees before loading: the model and its reserves, nothing more.
    # 64 GB Mac, H3 DiT + 0.6 GB LoRA with its 15.7 GB text encoder loaded natively (~36 GB free):
    # the encoder stays. 48 GB Mac with the same (~22 GB free): the encoder has to go.
    _os, _act, _lora, pin_free = compute_reserves(
        model_bytes=int(21.0 * _GIB), lora_bytes=int(0.6 * _GIB), bypass_lora_bytes=0, total_ram_bytes=64 * _GIB)
    assert int(21.0 * _GIB) + pin_free <= 36 * _GIB
    _os, _act, _lora, pin_free = compute_reserves(
        model_bytes=int(21.0 * _GIB), lora_bytes=int(0.6 * _GIB), bypass_lora_bytes=0, total_ram_bytes=48 * _GIB)
    assert int(21.0 * _GIB) + pin_free > 22 * _GIB


def test_settings_on_simulated_mac_sizes(monkeypatch, tmp_path):
    from _patches import model_streamer_mps as MS
    from _patches.model_streamer.policy import compute_auto_thresholds

    for k in list(os.environ):
        if k.startswith(("AS_STREAM_", "ASFP8_STREAM_")):
            monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(MS, "_CONFIG_PATH", str(tmp_path / "no_config.json"))
    monkeypatch.setattr(MS, "_config_cache_mtime", None)
    monkeypatch.setattr(MS, "_is_apple_silicon_mps", lambda: True)

    for ram in _SIM_MAC_RAM_GB:
        # psutil reports slightly less than the marketed size on real Macs
        total = int(ram * _GIB) - 7 * 1024 ** 2
        monkeypatch.setattr(MS.psutil, "virtual_memory", lambda total=total: types.SimpleNamespace(total=total))
        s = MS.get_settings()
        th = compute_auto_thresholds(total / _GIB)
        assert s.enabled is True, f"{ram} GB"
        assert s.max_ram_gb is None
        assert (s.threshold_gb, s.index_threshold_gb, s.clip_threshold_gb) == (
            th.diffusion_stream_gb, th.diffusion_index_gb, th.clip_stream_gb)
        assert s.index_threshold_gb <= s.threshold_gb
        assert s.mps_buffer_slots == (1 if ram <= 16 else 2)
        assert s.resident_cache_gb == -1.0 and s.clip_resident_cache_gb == 0.0 and s.min_free_ram_gb is None

        monkeypatch.setenv("AS_STREAM_MAX_RAM_GB", "48.5")
        assert MS.get_settings().enabled is (ram <= 48)
        monkeypatch.setenv("AS_STREAM_ENABLE", "0")
        assert MS.get_settings().enabled is False
        monkeypatch.delenv("AS_STREAM_ENABLE")
        monkeypatch.delenv("AS_STREAM_MAX_RAM_GB")


def _fake_vm(total, available):
    return lambda: types.SimpleNamespace(total=int(total), available=int(available), percent=0.0, used=0, free=int(available))


@requires_mps
def test_mps_toy_model_on_simulated_small_and_large_macs(monkeypatch):
    """The same model loads fully resident on a simulated 192 GB Mac, streams the part that
    does not fit on a simulated 8 GB Mac, and gives identical output on both."""
    _import_comfy()
    from _patches.model_streamer import arena as A
    from _patches.model_streamer import streamer
    from _patches.model_streamer.policy import compute_reserves

    device = torch.device("mps")
    cfg = streamer.StreamConfig(resident_cache_gb=-1.0, async_prefetch=True, mps_buffer_slots=2,
                                unload_other_models=False)
    with tempfile.TemporaryDirectory() as tmpdir:
        ref, stream_model, engine, _patcher, num_blocks = _toy_streaming_patcher(tmpdir, device, cfg)
        tokens = torch.tensor([[1, 2, 3, 4]], dtype=torch.long, device=device)
        ref_out = ref.to(device)(tokens).detach().cpu()
        try:
            # 192 GB Mac with 140 GB free
            monkeypatch.setattr(streamer.psutil, "virtual_memory", _fake_vm(192 * _GIB, 140 * _GIB))
            monkeypatch.setattr(A.psutil, "virtual_memory", _fake_vm(192 * _GIB, 140 * _GIB))
            engine.activate(device=device)
            assert engine.last_budget_plan.should_stream is False
            assert len(engine._resident_groups) == num_blocks
            assert engine.last_budget_plan.os_reserve_bytes == 6 * _GIB
            assert torch.equal(stream_model(tokens).detach().cpu(), ref_out)
            group = max(g.device_bytes for g in engine.all_groups)
            model_bytes = sum(g.device_bytes for g in engine.all_groups)
            engine.deactivate(release_arena=True)

            # 8 GB Mac (one MPS slot, as get_settings picks there) with room for about 1.5 blocks
            cfg.mps_buffer_slots = 1
            arena = engine.estimated_arena_bytes(slots=1)
            pin_free = compute_reserves(model_bytes=model_bytes, lora_bytes=0, bypass_lora_bytes=0,
                                        total_ram_bytes=8 * _GIB)[3]
            avail = pin_free + arena + int(1.5 * group)
            monkeypatch.setattr(streamer.psutil, "virtual_memory", _fake_vm(8 * _GIB, avail))
            monkeypatch.setattr(A.psutil, "virtual_memory", _fake_vm(8 * _GIB, avail))
            engine.activate(device=device)
            plan = engine.last_budget_plan
            assert plan.should_stream is True and plan.recommended_slots == 1
            assert plan.os_reserve_bytes == 2 * _GIB
            assert 1 <= len(engine._resident_groups) < num_blocks
            assert engine._arena.num_device_slots == 1
            for _ in range(2):
                assert torch.equal(stream_model(tokens).detach().cpu(), ref_out)
            assert engine._stats_blocks_streamed > 0
        finally:
            engine.shutdown()


@requires_mps
def test_streaming_load_frees_only_what_it_needs(monkeypatch):
    """On a big Mac a streamed model loads beside the models already there; other models are
    unloaded (and the MLX text generator released) only when the model would not fit."""
    _import_comfy()
    import comfy.model_management as mm
    import comfy.model_patcher
    from _patches import mlx_textgen
    from _patches.model_streamer import streamer
    from _patches.model_streamer.policy import compute_reserves

    device = torch.device("mps")
    cfg = streamer.StreamConfig(resident_cache_gb=-1.0, async_prefetch=True, mps_buffer_slots=2,
                                unload_other_models=True)
    released = []
    monkeypatch.setattr(mlx_textgen, "release", lambda reason="": released.append(reason))
    with tempfile.TemporaryDirectory() as tmpdir:
        _ref, _model, engine, patcher, _n = _toy_streaming_patcher(tmpdir, device, cfg)
        other = comfy.model_patcher.ModelPatcher(nn.Linear(64, 64), load_device=device,
                                                 offload_device=torch.device("cpu"))
        try:
            mm.load_models_gpu([other])
            monkeypatch.setattr(streamer.psutil, "virtual_memory", _fake_vm(128 * _GIB, 90 * _GIB))
            pin_free = compute_reserves(model_bytes=engine.total_disk_bytes(), lora_bytes=0,
                                        bypass_lora_bytes=0, total_ram_bytes=128 * _GIB)[3]
            needed = engine.memory_needed_bytes()
            assert needed == engine.total_disk_bytes() + pin_free
            assert engine.memory_needed_bytes(lora_bytes=_GIB, bypass_lora_bytes=_GIB) > needed

            # room for it: nothing is unloaded or released
            monkeypatch.setattr(mm, "get_free_memory", _fake_free_memory(needed))
            patcher._unload_other_loaded_models()
            assert any(lm.model is other for lm in mm.current_loaded_models)
            assert released == []

            # half of it free: the MLX text generator is released and the other model unloaded
            monkeypatch.setattr(mm, "get_free_memory", _fake_free_memory(needed // 2))
            patcher._unload_other_loaded_models()
            assert not any(lm.model is other for lm in mm.current_loaded_models)
            assert len(released) == 1

            # a resident cap streams the rest: it needs the cap, the buffers and the reserves
            monkeypatch.undo()
            monkeypatch.setattr(mlx_textgen, "release", lambda reason="": released.append(reason))
            engine.activate(device=device)
            engine.deactivate(release_arena=True)
            cfg.resident_cache_gb = 0.0
            monkeypatch.setattr(streamer.psutil, "virtual_memory", _fake_vm(128 * _GIB, 90 * _GIB))
            assert engine.memory_needed_bytes() == engine.estimated_arena_bytes() + pin_free
        finally:
            mm.unload_all_models()
            engine.shutdown()


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")
@pytest.mark.parametrize("tied", [False, True])
def test_text_generation_keeps_the_directly_read_weights_in_memory(tmp_path, tied):
    """Text generation reads the output head (or the embedding table that doubles as one) without
    calling its module, so no hook can stream it in: it was still a meta tensor and ComfyUI raised
    "Cannot copy out of meta tensor". Encoding keeps streaming everything, as before."""
    _import_comfy()
    import comfy.ops
    from _patches.model_streamer import disk_io, streamer

    device, dtype = torch.device("mps"), torch.bfloat16
    vocab, dim = 9000, 512
    ops = comfy.ops.manual_cast

    class _Body(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = ops.Embedding(vocab, dim, dtype=dtype)
            self.layers = nn.ModuleList([ops.Linear(dim, dim, dtype=dtype) for _ in range(3)])
            if not tied:
                self.lm_head = ops.Linear(dim, vocab, bias=False, dtype=dtype)

        def get_dynamic_vram__units(self):   # ComfyUI lists the head as a unit of its own
            return ([] if tied else [[self.lm_head]]) + list(self.layers), []

    class _TextEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _Body()

        def get_dynamic_vram__units(self):
            return self.model.get_dynamic_vram__units()

        def forward(self, ids):
            x = self.model.embed_tokens(ids)
            for layer in self.model.layers:
                x = x + layer(x)
            return x

        def logits(self, x):
            head = self.model.embed_tokens if tied else self.model.lm_head
            return torch.nn.functional.linear(x[:, -1:], head.weight.to(x))

    torch.manual_seed(3)
    ref = _TextEncoder().requires_grad_(False)
    for p in ref.parameters():
        p.normal_(std=0.02)
    path = str(tmp_path / "te.safetensors")
    _write_safetensors(path, {k: v.cpu() for k, v in ref.state_dict().items()})
    ref = ref.to(device)
    ids = torch.tensor([[1, 5, 8999, 42]], device=device)

    model = _TextEncoder()
    pool = disk_io.DirectFilePool(nocache=True)
    sd, _, _ = disk_io.load_meta_state_dict(path, file_pool=pool, small_tensor_max_bytes=64 * 1024)
    slices = streamer.snapshot_disk_slices(sd)
    model.load_state_dict(sd, strict=True, assign=True)
    cfg = streamer.StreamConfig(role="clip", resident_cache_gb=0.0, unload_other_models=False)
    engine = streamer.StreamingEngine(model, streamer.collect_disk_bindings(model, slices, key_prefix=""), pool, cfg,
                                      default_compute_dtype=dtype)
    head = model.model.embed_tokens if tied else model.model.lm_head
    try:
        with torch.inference_mode():
            engine.activate(device=device)
            assert not engine._resident_groups and head.weight.is_meta     # encoding: everything streams
            assert torch.equal(model(ids), ref(ids)) and not engine.needs_generation_rearm
            with engine.generation():
                assert engine.needs_generation_rearm
                engine.activate(device=device)
                assert not engine.needs_generation_rearm and engine._resident_groups
                assert torch.equal(model.logits(model(ids)), ref.logits(ref(ids)))
                engine._demote_resident_groups(10 ** 12)                    # memory pressure: only the layers may go
                assert head.weight.device.type == "mps"
                assert torch.equal(model.logits(model(ids)), ref.logits(ref(ids)))
            assert not engine.needs_generation_rearm
            engine.deactivate()
            assert head.weight.is_meta and not engine._direct_resident
            engine.activate(device=device)
            assert not engine._resident_groups and torch.equal(model(ids), ref(ids))
    finally:
        engine.shutdown()


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")
def test_clip_generate_tells_the_streaming_engine(monkeypatch):
    _import_comfy()
    import comfy.sd
    from _patches.model_streamer import loaders, streamer

    seen = []

    class _Clip:
        def generate(self, tokens, max_length=1):
            engine = getattr(self.patcher, "stream_engine", None)
            seen.append((tokens, max_length, getattr(engine, "generating", None)))
            return "ids"

    monkeypatch.setattr(comfy.sd, "CLIP", _Clip)
    loaders._hook_clip_generate()
    hooked = _Clip.generate
    loaders._hook_clip_generate()
    assert _Clip.generate is hooked                                        # once
    engine = object.__new__(streamer.StreamingEngine)
    engine.generating = False
    engine.shutdown = lambda: None
    clip = _Clip()
    clip.patcher = types.SimpleNamespace(stream_engine=engine)
    assert clip.generate("a", max_length=5) == "ids" and not engine.generating
    clip.patcher = types.SimpleNamespace()                                       # a normally loaded encoder
    clip.generate("b")
    assert seen == [("a", 5, True), ("b", 1, None)]
