"""Block-level SSD streaming engine and StreamingModelPatcher for ComfyUI on Apple Silicon.

Keeps multi-gigabyte model weights on SSD as zero-byte 'meta' tensors and streams
transformer blocks on demand through a fixed-size ping-pong arena using background
F_NOCACHE pread(2) prefetching overlapped with Metal/MPS GPU compute.

Integrated with ComfyUI-AppleSilicon-int8-Fast:
  - Uses RAM + (model + LoRA) size-aware budgeting from ``policy.py``.
  - Applies standard LoRAs on MPS (never CPU) and re-quantizes ``QuantizedTensor``
    weights via ``requantize_from_float`` so resident INT8/ConvRot weights keep 1x
    memory and stay on ``int8_linear_kernel_mps`` + fused model kernels.
  - Applies plain additive ``LoRAAdapter`` patches on streamed ``QuantizedTensor``
    Linear layers via lightweight in-place ``addmm_`` forward hooks, avoiding
    per-step ConvRot Hadamard dequant/merge/requant overhead.
"""

from __future__ import annotations

import collections
from concurrent.futures import Future, ThreadPoolExecutor
import contextlib
import dataclasses
from dataclasses import dataclass, field
import logging
import math
import threading
import time
import weakref

import psutil
import torch
import torch.nn as nn

import comfy.float
import comfy.lora
import comfy.model_management
import comfy.model_patcher
import comfy.ops
import comfy.utils
from comfy.patcher_extension import CallbacksMP
from comfy.quant_ops import QuantizedTensor, get_layout_class

from .arena import (
    MemoryPressureGuard,
    PingPongArena,
    _query_mps_allocator_limit,
    align_up,
    device_supports_dtype,
    empty_device_cache,
)
from .disk_io import DirectFilePool, DiskSlice
from .policy import MemoryBudgetPlan, compute_reserves, estimate_attached_lora_bytes, plan_memory_budget

logger = logging.getLogger("AppleSiliconStreamer")

_CORE_RESIDENT_MAX_SINGLE_BYTES = 64 * 1024 * 1024  # 64 MiB max per standalone non-block weight
_CORE_RESIDENT_MAX_TOTAL_BYTES = 384 * 1024 * 1024  # 384 MiB cap on non-block core weights


@dataclass(slots=True)
class StreamConfig:
    """User-configurable streaming and memory policy.

    ``resident_cache_gb < 0`` enables auto-sizing at activation time from
    ``(model_size, lora_size, total_ram)``.
    ``min_free_ram_gb is None`` computes OS + activation + LoRA headroom automatically.
    """

    resident_cache_gb: float = -1.0
    min_free_ram_gb: float | None = None
    async_prefetch: bool = True
    io_threads: int = 4
    mps_buffer_slots: int = 2
    use_nocache: bool = True
    unload_other_models: bool = True
    small_tensor_max_bytes: int = 256 * 1024
    role: str = "diffusion"
    stream_threshold_gb: float | None = None


@dataclass(slots=True)
class DiskPieceSpec:
    """One contiguous tensor slice belonging to a plain or quantized parameter."""

    attr_name: str
    disk_slice: DiskSlice | None
    slice_byte_offset: int
    disk_nbytes: int
    disk_dtype: torch.dtype
    disk_shape: tuple[int, ...]
    runtime_dtype: torch.dtype
    runtime_shape: tuple[int, ...]
    transpose_2d: bool = False
    resident_cpu: torch.Tensor | None = None


@dataclass
class DiskParamBinding:
    """Binding between a module parameter/buffer and its SSD safetensors backing."""

    full_key: str
    module: nn.Module
    param_name: str
    is_buffer: bool
    orig_meta_obj: torch.Tensor
    is_quantized: bool
    qt_ctx: object | None
    pieces: list[DiskPieceSpec]
    orig_shape: tuple[int, ...]
    compute_dtype: torch.dtype

    # Planned layout fields for current target device
    needs_cpu_dequant: bool = False
    needs_cpu_cast: bool = False
    raw_bytes: int = 0
    staged_bytes: int = 0
    device_bytes: int = 0
    piece_raw_offsets: list[int] = field(default_factory=list)
    piece_device_offsets: list[int] = field(default_factory=list)
    staged_offset: int = 0
    device_offset: int = 0

    def disk_total_bytes(self) -> int:
        return sum(p.disk_nbytes for p in self.pieces if p.disk_slice is not None)

    def bind_tensor(self, tensor: torch.Tensor) -> None:
        if self.is_buffer:
            self.module._buffers[self.param_name] = tensor
        else:
            if isinstance(tensor, nn.Parameter):
                self.module._parameters[self.param_name] = tensor
            else:
                self.module._parameters[self.param_name] = nn.Parameter(tensor, requires_grad=False)

    def restore_meta(self) -> None:
        if self.is_buffer:
            self.module._buffers[self.param_name] = self.orig_meta_obj
        else:
            self.module._parameters[self.param_name] = self.orig_meta_obj


@dataclass
class StreamGroup:
    """A unit of parameters streamed together (typically one transformer block)."""

    group_id: int
    name: str
    hook_module: nn.Module
    bindings: list[DiskParamBinding]
    next_group: StreamGroup | None = None

    # Planned arena sizes for current load_device
    raw_bytes: int = 0
    staged_bytes: int = 0
    device_bytes: int = 0
    direct_bulk_copy: bool = False

    # Live state
    is_resident: bool = False
    resident_tensors: list[torch.Tensor] = field(default_factory=list)
    has_patches: bool = False
    pinned: bool = False  # read without a forward call: may not go back to SSD while armed


def _set_mixed_precision_device(root_module: nn.Module, target_device) -> dict[nn.Module, object]:
    """Temporarily adjust factory_kwargs['device'] on MixedPrecisionOps modules."""
    saved: dict[nn.Module, object] = {}
    for m in root_module.modules():
        fk = getattr(m, "factory_kwargs", None)
        if isinstance(fk, dict) and "device" in fk:
            saved[m] = fk["device"]
            fk["device"] = target_device
    return saved


def _restore_mixed_precision_device(saved: dict[nn.Module, object], fallback_device=None) -> None:
    for m, prev in saved.items():
        m.factory_kwargs["device"] = fallback_device if fallback_device is not None else prev


def snapshot_disk_slices(state_dict: dict[str, torch.Tensor]) -> dict[str, DiskSlice]:
    """Capture key -> DiskSlice from a meta state_dict before load_state_dict mutates or drops keys."""
    out: dict[str, DiskSlice] = {}
    for k, v in state_dict.items():
        if not torch.is_tensor(v):
            continue
        ds = getattr(v.untyped_storage(), "_apple_ssd_slice", None)
        if ds is not None:
            out[k] = ds
    return out


def _get_inner_tensor(qt: QuantizedTensor, attr: str) -> torch.Tensor:
    if hasattr(qt, attr):
        return getattr(qt, attr)
    obj = qt
    for part in attr.split("."):
        obj = getattr(obj, part)
    return obj


def _lookup_quant_inner_slice(
    local_key: str,
    attr: str,
    inner: torch.Tensor,
    disk_slice_by_key: dict[str, DiskSlice],
) -> DiskSlice | None:
    ds = getattr(inner.untyped_storage(), "_apple_ssd_slice", None)
    if ds is not None:
        return ds
    if attr == "_qdata":
        return disk_slice_by_key.get(local_key)
    prefix = local_key[:-len("weight")] if local_key.endswith("weight") else f"{local_key}."
    norm = attr.removeprefix("_param_").lstrip("_")
    candidates = {
        "scale": ("weight_scale", "weight_s_rel", "weight_scale_2"),
        "block_scale": ("weight_scale",),
        "s_channel": ("weight_s_channel",),
        "codebook": ("weight_codebook",),
    }.get(norm, ())
    for suffix in candidates:
        cand = disk_slice_by_key.get(prefix + suffix)
        if cand is not None:
            return cand
    return None


def collect_disk_bindings(
    root_module: nn.Module,
    disk_slice_by_key: dict[str, DiskSlice],
    key_prefix: str = "",
) -> list[DiskParamBinding]:
    """Walk *root_module* after assign=True load_state_dict and reconcile every meta tensor to its DiskSlice."""
    bindings: list[DiskParamBinding] = []

    def _process_entry(module: nn.Module, mod_name: str, entry_name: str, tensor: torch.Tensor, is_buffer: bool) -> None:
        if tensor is None:
            return
        local_key = f"{mod_name}.{entry_name}" if mod_name else entry_name
        full_key = f"{key_prefix}{local_key}"

        if isinstance(tensor, QuantizedTensor):
            inner_names, qt_ctx = tensor.__tensor_flatten__()
            inners = [(attr, _get_inner_tensor(tensor, attr)) for attr in inner_names]
            if not any(t.is_meta for _, t in inners):
                return

            pieces: list[DiskPieceSpec] = []
            missing_any = False
            for attr, inner in inners:
                if inner.is_meta:
                    ds = _lookup_quant_inner_slice(local_key, attr, inner, disk_slice_by_key)
                    if ds is None:
                        missing_any = True
                        break
                    has_storage_slice = getattr(inner.untyped_storage(), "_apple_ssd_slice", None) is not None
                    byte_off = inner.storage_offset() * inner.element_size() if has_storage_slice else 0
                    disk_nbytes = inner.numel() * ds.dtype.itemsize if has_storage_slice else ds.nbytes
                    disk_shape = tuple(inner.shape) if has_storage_slice else ds.shape
                    pieces.append(
                        DiskPieceSpec(
                            attr_name=attr,
                            disk_slice=ds,
                            slice_byte_offset=byte_off,
                            disk_nbytes=disk_nbytes,
                            disk_dtype=ds.dtype,
                            disk_shape=disk_shape,
                            runtime_dtype=inner.dtype,
                            runtime_shape=tuple(inner.shape),
                        )
                    )
                else:
                    pieces.append(
                        DiskPieceSpec(
                            attr_name=attr,
                            disk_slice=None,
                            slice_byte_offset=0,
                            disk_nbytes=0,
                            disk_dtype=inner.dtype,
                            disk_shape=tuple(inner.shape),
                            runtime_dtype=inner.dtype,
                            runtime_shape=tuple(inner.shape),
                            resident_cpu=inner.detach().to(device="cpu").contiguous(),
                        )
                    )

            if missing_any:
                logger.warning("[AppleSilicon-int8-Fast/streamer] Missing disk slice for quantized key '%s'; zero-initializing.", full_key)
                orig_shape = tuple(getattr(tensor._params, "orig_shape", tensor.shape))
                orig_dtype = getattr(tensor._params, "orig_dtype", torch.bfloat16)
                zeros = torch.zeros(orig_shape, dtype=orig_dtype, device="cpu")
                if is_buffer:
                    module._buffers[entry_name] = zeros
                else:
                    module._parameters[entry_name] = nn.Parameter(zeros, requires_grad=False)
                return

            orig_shape = tuple(getattr(tensor._params, "orig_shape", tensor.shape))
            orig_dtype = getattr(tensor._params, "orig_dtype", torch.bfloat16)
            bindings.append(
                DiskParamBinding(
                    full_key=full_key,
                    module=module,
                    param_name=entry_name,
                    is_buffer=is_buffer,
                    orig_meta_obj=tensor,
                    is_quantized=True,
                    qt_ctx=qt_ctx,
                    pieces=pieces,
                    orig_shape=orig_shape,
                    compute_dtype=orig_dtype,
                )
            )
            return

        if not tensor.is_meta:
            return

        ds = getattr(tensor.untyped_storage(), "_apple_ssd_slice", None)
        transpose_2d = False
        if ds is not None:
            if not tensor.is_contiguous():
                if tensor.ndim == 2 and tensor.transpose(0, 1).is_contiguous():
                    transpose_2d = True
                    disk_shape = (tensor.shape[1], tensor.shape[0])
                    byte_off = tensor.storage_offset() * tensor.element_size()
                    disk_nbytes = tensor.numel() * ds.dtype.itemsize
                else:
                    raise ValueError(f"Unsupported non-contiguous meta tensor for '{full_key}' (shape={tensor.shape})")
            else:
                byte_off = tensor.storage_offset() * tensor.element_size()
                disk_nbytes = tensor.numel() * ds.dtype.itemsize
                disk_shape = tuple(tensor.shape)
        else:
            ds = disk_slice_by_key.get(local_key)
            if ds is None:
                zeros = torch.zeros(tensor.shape, dtype=tensor.dtype, device="cpu")
                if is_buffer:
                    module._buffers[entry_name] = zeros
                else:
                    module._parameters[entry_name] = nn.Parameter(zeros, requires_grad=False)
                return
            byte_off = 0
            disk_nbytes = ds.nbytes
            disk_shape = ds.shape
            if (
                ds.shape != tuple(tensor.shape)
                and len(ds.shape) == 2
                and len(tensor.shape) == 2
                and ds.shape == (tensor.shape[1], tensor.shape[0])
            ):
                transpose_2d = True

        piece = DiskPieceSpec(
            attr_name="",
            disk_slice=ds,
            slice_byte_offset=byte_off,
            disk_nbytes=disk_nbytes,
            disk_dtype=ds.dtype,
            disk_shape=disk_shape,
            runtime_dtype=tensor.dtype,
            runtime_shape=tuple(tensor.shape),
            transpose_2d=transpose_2d,
        )
        bindings.append(
            DiskParamBinding(
                full_key=full_key,
                module=module,
                param_name=entry_name,
                is_buffer=is_buffer,
                orig_meta_obj=tensor,
                is_quantized=False,
                qt_ctx=None,
                pieces=[piece],
                orig_shape=tuple(tensor.shape),
                compute_dtype=tensor.dtype,
            )
        )

    for mod_name, module in root_module.named_modules():
        for param_name, param in list(module._parameters.items()):
            _process_entry(module, mod_name, param_name, param, is_buffer=False)
        for buf_name, buf in list(module._buffers.items()):
            _process_entry(module, mod_name, buf_name, buf, is_buffer=True)

    return bindings


def _select_safe_compute_dtype(device: torch.device, preferred: torch.dtype) -> torch.dtype:
    if device_supports_dtype(device, preferred):
        return preferred
    if device.type == "mps":
        if comfy.model_management.should_use_bf16(device):
            return torch.bfloat16
        return torch.float16
    return torch.float32


def _is_plain_linear_module(mod: nn.Module) -> bool:
    """True for plain 2D Linear layers (nn.Linear, manual_cast.Linear, MixedPrecisionOps.Linear)."""
    if isinstance(mod, (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.Embedding)):
        return False
    if hasattr(mod, "num_experts"):
        return False
    if isinstance(mod, nn.Linear):
        return True
    return hasattr(mod, "in_features") and hasattr(mod, "out_features")


def _extract_plain_linear_loras(
    binding: DiskParamBinding,
    patches: list,
) -> list[tuple[torch.Tensor, torch.Tensor, float]] | None:
    """Return [(up, down, scale), ...] when *patches* on a quantized 2D Linear binding are all
    plain additive LoRAAdapter weights that can be applied on-the-fly without dequantizing
    and re-quantizing the base weight on every streamed step. Returns None otherwise.
    """
    if (
        not patches
        or not binding.is_quantized
        or binding.needs_cpu_dequant
        or binding.is_buffer
        or binding.param_name != "weight"
        or len(binding.orig_shape) != 2
        or not _is_plain_linear_module(binding.module)
    ):
        return None

    try:
        from comfy.weight_adapter.base import WeightAdapterBase
        from comfy.weight_adapter.lora import LoRAAdapter
    except Exception:
        return None

    out_f, in_f = binding.orig_shape
    extracted: list[tuple[torch.Tensor, torch.Tensor, float]] = []
    for p in patches:
        if not isinstance(p, (list, tuple)) or len(p) < 5:
            return None
        strength, v, strength_model, offset, function = p[0], p[1], p[2], p[3], p[4]
        if strength_model != 1.0 or offset is not None or function is not None:
            return None
        if type(v) is not LoRAAdapter or getattr(v, "is_conv", False):
            return None
        if type(v).g is not WeightAdapterBase.g:
            return None
        w = getattr(v, "weights", None)
        if not isinstance(w, (list, tuple)) or len(w) < 4:
            return None
        if w[3] is not None or any(extra is not None for extra in w[4:]):
            return None
        up, down, alpha = w[0], w[1], w[2]
        if not (torch.is_tensor(up) and torch.is_tensor(down)):
            return None
        if up.ndim != 2 or down.ndim != 2:
            return None
        if up.shape[0] != out_f or down.shape[1] != in_f or up.shape[1] != down.shape[0]:
            return None
        rank = down.shape[0]
        if rank <= 0:
            return None
        base_scale = (float(alpha) / rank) if alpha is not None else 1.0
        eff_scale = float(strength) * base_scale
        if eff_scale != 0.0:
            extracted.append((up, down, eff_scale))
    return extracted


def _tensor_footprint_bytes(t: torch.Tensor) -> int:
    if isinstance(t, QuantizedTensor):
        inner_names, _ = t.__tensor_flatten__()
        return sum(int(_get_inner_tensor(t, a).nbytes) for a in inner_names)
    return int(t.nbytes)


class StreamingEngine:
    """Manages SSD-backed streaming execution, async prefetching, and memory budgets for a model."""

    def __init__(
        self,
        model: nn.Module,
        bindings: list[DiskParamBinding],
        file_pool: DirectFilePool,
        config: StreamConfig,
        default_compute_dtype: torch.dtype | None = None,
    ):
        self.model = model
        self.bindings = bindings
        self.file_pool = file_pool
        self.config = config
        self.default_compute_dtype = default_compute_dtype

        self.block_sequences: list[list[StreamGroup]] = []
        self.all_groups: list[StreamGroup] = []
        self.core_resident_bindings: list[DiskParamBinding] = []
        self.row_gather_embeddings: list[DiskParamBinding] = []

        self._device: torch.device | None = None
        self._arena: PingPongArena | None = None
        self._guard: MemoryPressureGuard | None = None
        self._io_executor: ThreadPoolExecutor | None = None
        self._prefetch_executor: ThreadPoolExecutor | None = None
        self.last_budget_plan: MemoryBudgetPlan | None = None

        self._hooks: list[torch.utils.hooks.RemovableHandle] = []
        self._root_guard_hooks: list[torch.utils.hooks.RemovableHandle] = []
        self._lora_hooks: list[torch.utils.hooks.RemovableHandle] = []
        self._lora_force_forward_backups: list[tuple[nn.Module, bool, bool]] = []
        self._streamed_lora_hook_keys: set[str] = set()
        self._wrapped_embeddings: list[tuple[nn.Module, object]] = []
        self._resident_groups: list[StreamGroup] = []
        self._core_resident_active = False
        self._direct_resident: list[DiskParamBinding] = []
        self._is_active = False
        self._reactivating = False
        self.generating = False
        self._armed_for_generation = False
        self._last_patcher_ref: weakref.ref | None = None
        self._small_cpu_backups: list[tuple[nn.Module, str, bool, torch.Tensor]] = []
        self._active_stack: list[tuple[StreamGroup, int]] = []
        self._pending_prefetch: tuple[int, int, Future] | None = None
        self._patches: dict[str, list] = {}
        self._lock = threading.RLock()
        self._stats_blocks_streamed = 0
        self._stats_prefetch_hits = 0
        self._stats_bytes_read = 0
        self._stats_io_seconds = 0.0

        self._discover_groups()

    @contextlib.contextmanager
    def generation(self):
        """Around CLIP.generate(). Encoding a prompt is one pass, so a streamed text encoder keeps
        nothing in memory by default; generating text is one pass per token. While it lasts, keep
        what fits, as for a diffusion model, and always the weights read without a forward call."""
        prev, self.generating = self.generating, True
        try:
            yield
        finally:
            self.generating = prev

    @property
    def needs_generation_rearm(self) -> bool:
        return self.generating and not self._armed_for_generation

    def _resident_gb(self) -> float:
        gb = self.config.resident_cache_gb
        return -1.0 if self.generating and gb == 0.0 else gb

    def _direct_read_ids(self) -> set[int]:
        """Weights text generation reads straight from the module, so that no forward hook can stream
        them in: each encoder's lm_head, or its embedding table when that doubles as the head."""
        heads = [b for b in self.bindings if b.full_key.endswith("lm_head.weight")]
        with_head = {b.full_key.split(".", 1)[0] for b in heads}
        tied = [b for b in self.bindings
                if b.full_key.endswith("embed_tokens.weight") and b.full_key.split(".", 1)[0] not in with_head]
        return {id(b) for b in heads + tied}

    def _discover_groups(self) -> None:
        bindings_by_module: dict[nn.Module, list[DiskParamBinding]] = collections.defaultdict(list)
        for b in self.bindings:
            bindings_by_module[b.module].append(b)

        covered: set[int] = set()
        next_group_id = 0

        def _collect_subtree_bindings(root: nn.Module) -> list[DiskParamBinding]:
            found: list[DiskParamBinding] = []
            for sub in root.modules():
                for b in bindings_by_module.get(sub, ()):
                    if id(b) not in covered:
                        found.append(b)
            return found

        unit_candidates: list[list[nn.Module]] = []
        for candidate_root in (self.model, getattr(self.model, "diffusion_model", None)):
            if candidate_root is None:
                continue
            get_units = getattr(candidate_root, "get_dynamic_vram__units", None)
            if callable(get_units):
                primary, tail = get_units()
                for seq in (primary, tail):
                    flat = [u[0] if isinstance(u, (list, tuple)) else u for u in seq if u is not None]
                    if flat:
                        unit_candidates.append(flat)

        for seq in unit_candidates:
            group_seq: list[StreamGroup] = []
            for idx, blk in enumerate(seq):
                blk_bindings = _collect_subtree_bindings(blk)
                if not blk_bindings:
                    continue
                for b in blk_bindings:
                    covered.add(id(b))
                grp = StreamGroup(
                    group_id=next_group_id,
                    name=f"unit_{idx}",
                    hook_module=blk,
                    bindings=blk_bindings,
                )
                next_group_id += 1
                group_seq.append(grp)
            if group_seq:
                for i in range(len(group_seq) - 1):
                    group_seq[i].next_group = group_seq[i + 1]
                self.block_sequences.append(group_seq)
                self.all_groups.extend(group_seq)

        for ml_name, module in self.model.named_modules():
            if not isinstance(module, nn.ModuleList) or len(module) == 0:
                continue
            group_seq = []
            for idx, child in enumerate(module):
                child_bindings = _collect_subtree_bindings(child)
                if not child_bindings:
                    continue
                for b in child_bindings:
                    covered.add(id(b))
                grp = StreamGroup(
                    group_id=next_group_id,
                    name=f"{ml_name}.{idx}" if ml_name else str(idx),
                    hook_module=child,
                    bindings=child_bindings,
                )
                next_group_id += 1
                group_seq.append(grp)
            if group_seq:
                for i in range(len(group_seq) - 1):
                    group_seq[i].next_group = group_seq[i + 1]
                self.block_sequences.append(group_seq)
                self.all_groups.extend(group_seq)

        core_bytes = 0
        remaining_by_mod: dict[nn.Module, list[DiskParamBinding]] = collections.defaultdict(list)
        for b in self.bindings:
            if id(b) not in covered:
                remaining_by_mod[b.module].append(b)

        for mod, mod_bindings in remaining_by_mod.items():
            if (
                isinstance(mod, nn.Embedding)
                and len(mod_bindings) == 1
                and not mod_bindings[0].is_buffer
                and mod_bindings[0].param_name == "weight"
                and len(mod_bindings[0].orig_shape) == 2
                and getattr(mod, "max_norm", None) is None
                and mod_bindings[0].disk_total_bytes() > 8 * 1024 * 1024
            ):
                b0 = mod_bindings[0]
                is_plain_row_emb = (
                    not b0.is_quantized
                    and type(mod).forward in (
                        nn.Embedding.forward,
                        comfy.ops.disable_weight_init.Embedding.forward,
                        comfy.ops.manual_cast.Embedding.forward,
                    )
                    and b0.pieces[0].disk_slice is not None
                    and not b0.pieces[0].transpose_2d
                )
                is_int8_row_emb = (
                    b0.is_quantized
                    and getattr(mod, "quant_format", None) == "int8_tensorwise"
                    and getattr(mod, "layout_type", None) is not None
                    and any(p.attr_name == "_qdata" and p.disk_slice is not None and len(p.disk_shape) == 2 for p in b0.pieces)
                )
                if is_plain_row_emb or is_int8_row_emb:
                    self.row_gather_embeddings.append(b0)
                    covered.add(id(b0))
                    continue

            is_leaf = len(list(mod.children())) == 0
            mod_disk_bytes = sum(b.disk_total_bytes() for b in mod_bindings)

            if (
                not is_leaf
                or (
                    mod_disk_bytes <= _CORE_RESIDENT_MAX_SINGLE_BYTES
                    and core_bytes + mod_disk_bytes <= _CORE_RESIDENT_MAX_TOTAL_BYTES
                )
            ):
                self.core_resident_bindings.extend(mod_bindings)
                core_bytes += mod_disk_bytes
                for b in mod_bindings:
                    covered.add(id(b))
                continue

            grp = StreamGroup(
                group_id=next_group_id,
                name=mod_bindings[0].full_key.rsplit(".", 1)[0],
                hook_module=mod,
                bindings=mod_bindings,
            )
            next_group_id += 1
            self.all_groups.append(grp)
            for b in mod_bindings:
                covered.add(id(b))

        assert len(covered) == len(self.bindings), (
            f"Unmapped disk bindings detected ({len(covered)}/{len(self.bindings)})"
        )

    def _plan_binding(self, binding: DiskParamBinding, device: torch.device) -> None:
        binding.piece_raw_offsets = []
        binding.piece_device_offsets = []
        binding.needs_cpu_dequant = False
        binding.needs_cpu_cast = False
        binding.raw_bytes = 0
        binding.staged_bytes = 0
        binding.device_bytes = 0

        if binding.is_quantized:
            all_dtypes_supported = all(
                device_supports_dtype(device, p.runtime_dtype) and device_supports_dtype(device, p.disk_dtype)
                for p in binding.pieces
            )
            binding.needs_cpu_dequant = not all_dtypes_supported
            raw_off = 0
            for p in binding.pieces:
                if p.disk_slice is not None:
                    binding.piece_raw_offsets.append(raw_off)
                    raw_off += align_up(p.disk_nbytes)
                else:
                    binding.piece_raw_offsets.append(-1)
            binding.raw_bytes = raw_off

            if binding.needs_cpu_dequant:
                target_dtype = _select_safe_compute_dtype(
                    device,
                    self.default_compute_dtype or binding.compute_dtype,
                )
                binding.compute_dtype = target_dtype
                out_bytes = math.prod(binding.orig_shape) * target_dtype.itemsize
                binding.staged_bytes = align_up(out_bytes)
                binding.device_bytes = align_up(out_bytes)
            else:
                dev_off = 0
                for p in binding.pieces:
                    if p.disk_slice is not None:
                        nbytes = math.prod(p.runtime_shape) * p.runtime_dtype.itemsize
                    else:
                        nbytes = p.resident_cpu.nbytes if p.resident_cpu is not None else 0
                    binding.piece_device_offsets.append(dev_off)
                    dev_off += align_up(nbytes)
                binding.device_bytes = dev_off
                for p in binding.pieces:
                    if p.disk_slice is not None and p.disk_dtype != p.runtime_dtype:
                        binding.needs_cpu_cast = True
                        binding.staged_bytes = dev_off
                        break
        else:
            p = binding.pieces[0]
            binding.piece_raw_offsets = [0]
            binding.raw_bytes = align_up(p.disk_nbytes)

            target_dtype = p.runtime_dtype
            if not device_supports_dtype(device, target_dtype):
                target_dtype = _select_safe_compute_dtype(
                    device,
                    self.default_compute_dtype or torch.bfloat16,
                )
                p.runtime_dtype = target_dtype
                binding.compute_dtype = target_dtype

            needs_cast = (p.disk_dtype != target_dtype) or p.transpose_2d
            binding.needs_cpu_cast = needs_cast
            out_bytes = math.prod(p.runtime_shape) * target_dtype.itemsize
            binding.device_bytes = align_up(out_bytes)
            binding.piece_device_offsets = [0]
            binding.staged_bytes = align_up(out_bytes) if needs_cast else 0

    def _plan_groups(self, device: torch.device) -> None:
        for b in self.core_resident_bindings:
            self._plan_binding(b, device)

        for grp in self.all_groups:
            raw_off = 0
            staged_off = 0
            dev_off = 0
            any_staged = False
            any_resident_cpu_pieces = False
            for b in grp.bindings:
                self._plan_binding(b, device)
                b.piece_raw_offsets = [o + raw_off if o >= 0 else -1 for o in b.piece_raw_offsets]
                raw_off += b.raw_bytes

                b.staged_offset = staged_off
                if b.needs_cpu_dequant or b.needs_cpu_cast:
                    any_staged = True
                    staged_off += b.staged_bytes

                b.device_offset = dev_off
                if not b.needs_cpu_dequant and b.piece_device_offsets:
                    b.piece_device_offsets = [o + dev_off for o in b.piece_device_offsets]
                dev_off += b.device_bytes

                if any(p.resident_cpu is not None for p in b.pieces):
                    any_resident_cpu_pieces = True

            grp.raw_bytes = raw_off
            grp.staged_bytes = staged_off
            grp.device_bytes = dev_off
            grp.direct_bulk_copy = (
                not any_staged
                and not any_resident_cpu_pieces
                and raw_off == dev_off
                and raw_off > 0
            )

    def _ensure_executors(self) -> None:
        if self._io_executor is None and self.config.io_threads > 1:
            self._io_executor = ThreadPoolExecutor(
                max_workers=self.config.io_threads,
                thread_name_prefix="ssd-io",
            )
        if self._prefetch_executor is None and self.config.async_prefetch:
            self._prefetch_executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="ssd-prefetch",
            )

    def _cancel_pending_prefetch(self) -> None:
        pending = self._pending_prefetch
        self._pending_prefetch = None
        if pending is not None:
            _, _, fut = pending
            try:
                fut.result()
            except Exception:
                pass

    def _read_group_to_cpu(self, group: StreamGroup, cpu_slot: int) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Read all SSD slices of *group* into CPU arena and run any required CPU cast/dequant."""
        t0 = time.perf_counter()
        raw_buf = self._arena.ensure_cpu_raw(group.raw_bytes, slot=cpu_slot) if group.raw_bytes > 0 else None
        raw_base = raw_buf.data_ptr() if raw_buf is not None else 0

        jobs: list[tuple[str, int, int, int]] = []
        bytes_read = 0
        for b in group.bindings:
            for p, off in zip(b.pieces, b.piece_raw_offsets):
                if p.disk_slice is not None and p.disk_nbytes > 0:
                    jobs.append((
                        p.disk_slice.path,
                        p.disk_slice.offset + p.slice_byte_offset,
                        raw_base + off,
                        p.disk_nbytes,
                    ))
                    bytes_read += p.disk_nbytes

        if jobs:
            self.file_pool.read_batch(jobs, executor=self._io_executor)

        staged_buf = self._arena.ensure_cpu_staged(group.staged_bytes, slot=cpu_slot) if group.staged_bytes > 0 else None

        if staged_buf is not None:
            for b in group.bindings:
                if b.needs_cpu_dequant:
                    cpu_actuals: dict[str, torch.Tensor] = {}
                    for p, off in zip(b.pieces, b.piece_raw_offsets):
                        if p.disk_slice is not None:
                            t = raw_buf[off : off + p.disk_nbytes].view(p.disk_dtype).view(p.disk_shape)
                            if p.disk_dtype != p.runtime_dtype:
                                if p.disk_dtype.itemsize == p.runtime_dtype.itemsize:
                                    t = t.view(p.runtime_dtype)
                                else:
                                    t = t.to(dtype=p.runtime_dtype)
                            if tuple(t.shape) != p.runtime_shape:
                                t = t.reshape(p.runtime_shape)
                            cpu_actuals[p.attr_name] = t
                        else:
                            cpu_actuals[p.attr_name] = p.resident_cpu
                    cpu_qt = QuantizedTensor.__tensor_unflatten__(cpu_actuals, b.qt_ctx, 0, 0)
                    dequant = cpu_qt.dequantize()
                    if dequant.dtype != b.compute_dtype:
                        dequant = dequant.to(dtype=b.compute_dtype)
                    out_nbytes = math.prod(b.orig_shape) * b.compute_dtype.itemsize
                    dst_view = staged_buf[b.staged_offset : b.staged_offset + out_nbytes].view(b.compute_dtype).view(b.orig_shape)
                    dst_view.copy_(dequant.reshape(b.orig_shape))
                elif b.needs_cpu_cast:
                    if not b.is_quantized:
                        p = b.pieces[0]
                        off = b.piece_raw_offsets[0]
                        src = raw_buf[off : off + p.disk_nbytes].view(p.disk_dtype).view(p.disk_shape)
                        if p.transpose_2d:
                            src = src.transpose(0, 1)
                        out_nbytes = math.prod(p.runtime_shape) * p.runtime_dtype.itemsize
                        dst_view = staged_buf[b.staged_offset : b.staged_offset + out_nbytes].view(p.runtime_dtype).view(p.runtime_shape)
                        dst_view.copy_(src.reshape(p.runtime_shape))
                    else:
                        sub_off = b.staged_offset
                        for p, r_off in zip(b.pieces, b.piece_raw_offsets):
                            if p.disk_slice is not None:
                                src = raw_buf[r_off : r_off + p.disk_nbytes].view(p.disk_dtype).view(p.disk_shape)
                                out_nbytes = math.prod(p.runtime_shape) * p.runtime_dtype.itemsize
                                dst = staged_buf[sub_off : sub_off + out_nbytes].view(p.runtime_dtype).view(p.runtime_shape)
                                dst.copy_(src.reshape(p.runtime_shape))
                                sub_off += align_up(out_nbytes)
                            elif p.resident_cpu is not None:
                                sub_off += align_up(p.resident_cpu.nbytes)

        self._stats_bytes_read += bytes_read
        self._stats_io_seconds += time.perf_counter() - t0
        return raw_buf, staged_buf

    def _schedule_prefetch(self, target_group: StreamGroup | None) -> None:
        if (
            target_group is None
            or target_group.is_resident
            or not self.config.async_prefetch
            or self._prefetch_executor is None
        ):
            return
        cpu_slot = 0
        if self._device is not None and self._device.type == "cpu":
            if self._arena is None or self._arena.num_device_slots < 2:
                return
            active_slots = {s for _, s in self._active_stack}
            free_slots = [i for i in range(self._arena.num_device_slots) if i not in active_slots]
            if not free_slots:
                return
            cpu_slot = free_slots[0]
        self._cancel_pending_prefetch()
        fut = self._prefetch_executor.submit(self._read_group_to_cpu, target_group, cpu_slot)
        self._pending_prefetch = (target_group.group_id, cpu_slot, fut)

    def _attach_streamed_lora_hooks_for_group(self, group: StreamGroup, device: torch.device) -> None:
        """Attach lightweight additive forward hooks for plain LoRAAdapters on streamed INT8/quantized
        Linear modules, avoiding per-step ConvRot Hadamard dequant + dense LoRA matmul + requant."""
        if not self._patches:
            return
        stage_dtype = _select_safe_compute_dtype(device, self.default_compute_dtype or torch.bfloat16)
        if stage_dtype not in (torch.float16, torch.bfloat16, torch.float32):
            stage_dtype = torch.bfloat16

        for b in group.bindings:
            if b.full_key in self._streamed_lora_hook_keys:
                continue
            patches = self._patches.get(b.full_key)
            if not patches:
                continue
            loras = _extract_plain_linear_loras(b, patches)
            if loras is None:
                continue
            if not loras:
                # All LoRA strengths were 0.0: no hook needed and skip weight merge.
                self._streamed_lora_hook_keys.add(b.full_key)
                continue

            staged_pairs: list[tuple[torch.Tensor, torch.Tensor, float]] = []
            for up, down, scale in loras:
                down_dev = down.detach().to(device=device, dtype=stage_dtype).contiguous()
                up_t_dev = up.detach().to(device=device, dtype=stage_dtype).t().contiguous()
                staged_pairs.append((down_dev, up_t_dev, scale))

            def _make_lora_hook(pairs):
                def _lora_post_hook(_mod, inputs, output):
                    if not inputs or not torch.is_tensor(output) or not torch.is_tensor(inputs[0]):
                        return output
                    x = inputs[0]
                    if x.device != output.device or output.dtype != x.dtype:
                        return output
                    if x.numel() == 0 or output.numel() == 0:
                        return output
                    out = output if output.is_contiguous() else output.contiguous()
                    out_2d = out.view(-1, out.shape[-1])
                    for down_c, up_t, scale in pairs:
                        if x.shape[-1] != down_c.shape[1] or out.shape[-1] != up_t.shape[1]:
                            continue
                        d = down_c if (down_c.dtype == x.dtype and down_c.device == x.device) else down_c.to(device=x.device, dtype=x.dtype)
                        u = up_t if (up_t.dtype == x.dtype and up_t.device == x.device) else up_t.to(device=x.device, dtype=x.dtype)
                        hidden = torch.nn.functional.linear(x, d).reshape(-1, d.shape[0])
                        out_2d.addmm_(hidden, u, alpha=scale)
                    return out

                return _lora_post_hook

            had_ff = "comfy_force_forward" in b.module.__dict__
            prev_ff = b.module.__dict__.get("comfy_force_forward", False)
            self._lora_force_forward_backups.append((b.module, had_ff, prev_ff))
            b.module.comfy_force_forward = True
            self._lora_hooks.append(b.module.register_forward_hook(_make_lora_hook(staged_pairs)))
            self._streamed_lora_hook_keys.add(b.full_key)

    def _apply_lora_if_needed(self, binding: DiskParamBinding, tensor: torch.Tensor) -> torch.Tensor:
        if binding.full_key in self._streamed_lora_hook_keys:
            return tensor
        patches = self._patches.get(binding.full_key)
        if not patches:
            return tensor

        orig_qt = tensor if isinstance(tensor, QuantizedTensor) else None
        if orig_qt is not None and not binding.needs_cpu_dequant and orig_qt.device.type == "mps":
            try:
                from .. import int8_lora_merge_mps
                seed = comfy.utils.string_to_seed(binding.full_key)
                fast_merged = int8_lora_merge_mps.try_fast_int8_lora_merge(
                    orig_qt, patches, binding.full_key, orig_qt.device, seed=seed
                )
                if fast_merged is not None:
                    return fast_merged
            except Exception as exc:
                logger.debug(
                    "[AppleSilicon-int8-Fast/streamer] fast INT8 LoRA merge fallback for %s (%s)",
                    binding.full_key,
                    exc,
                )
        if orig_qt is not None:
            tensor = orig_qt.dequantize()

        compute_dtype = self.default_compute_dtype or tensor.dtype
        if compute_dtype not in (torch.float16, torch.bfloat16, torch.float32):
            compute_dtype = torch.bfloat16

        # calculate_weight mutates or returns a fresh float/bf16 tensor; copy first so we never
        # clobber shared arena assumptions when in-place ops occur.
        work = tensor.to(dtype=compute_dtype, copy=True)
        patched = comfy.lora.calculate_weight(patches, work, binding.full_key, intermediate_dtype=compute_dtype)

        # Preserve QuantizedTensor layout (e.g. INT8 ConvRot) just like ComfyUI's
        # MixedPrecisionOps.Linear.set_weight(), so weights stay 1x size and keep
        # int8_linear_kernel_mps + fused model shaders active.
        if (
            orig_qt is not None
            and not binding.needs_cpu_dequant
            and hasattr(orig_qt, "requantize_from_float")
            and tuple(patched.shape) == tuple(orig_qt.shape)
        ):
            try:
                seed = comfy.utils.string_to_seed(binding.full_key)
                requant = orig_qt.requantize_from_float(
                    patched,
                    scale="recalculate",
                    stochastic_rounding=seed,
                    inplace_ops=True,
                )
                if requant.dtype != orig_qt.dtype:
                    requant = requant.to(orig_qt.dtype)
                return requant
            except Exception as exc:
                logger.debug(
                    "[AppleSilicon-int8-Fast/streamer] requantize_from_float failed for %s (%s); keeping %s weight.",
                    binding.full_key,
                    exc,
                    patched.dtype,
                )

        if patched.dtype != binding.compute_dtype and device_supports_dtype(patched.device, binding.compute_dtype):
            patched = comfy.float.stochastic_rounding(
                patched,
                binding.compute_dtype,
                seed=comfy.utils.string_to_seed(binding.full_key),
            )
        return patched

    def _materialize_binding_from_cpu(
        self,
        binding: DiskParamBinding,
        raw_buf: torch.Tensor | None,
        staged_buf: torch.Tensor | None,
        dev_buf: torch.Tensor | None,
        bulk_copied: bool,
        *,
        apply_lora: bool = True,
    ) -> torch.Tensor:
        device = self._device
        if binding.needs_cpu_dequant:
            out_nbytes = math.prod(binding.orig_shape) * binding.compute_dtype.itemsize
            src_bytes = staged_buf[binding.staged_offset : binding.staged_offset + out_nbytes]
            if dev_buf is None:
                tensor = src_bytes.view(binding.compute_dtype).view(binding.orig_shape)
            else:
                dst_bytes = dev_buf[binding.device_offset : binding.device_offset + out_nbytes]
                dst_bytes.copy_(src_bytes)
                tensor = dst_bytes.view(binding.compute_dtype).view(binding.orig_shape)
            num_experts = getattr(binding.module, "num_experts", None)
            if num_experts is not None and tensor.ndim == 2:
                tensor = tensor.view(num_experts, binding.module.out_features, binding.module.in_features)
            return self._apply_lora_if_needed(binding, tensor) if apply_lora else tensor

        if binding.is_quantized:
            actuals: dict[str, torch.Tensor] = {}
            sub_staged = binding.staged_offset
            for p, r_off, d_off in zip(binding.pieces, binding.piece_raw_offsets, binding.piece_device_offsets):
                if p.disk_slice is not None:
                    out_nbytes = math.prod(p.runtime_shape) * p.runtime_dtype.itemsize
                    if dev_buf is None:
                        if binding.needs_cpu_cast:
                            src = staged_buf[sub_staged : sub_staged + out_nbytes]
                            sub_staged += align_up(out_nbytes)
                        else:
                            src = raw_buf[r_off : r_off + p.disk_nbytes]
                        t = src.view(p.runtime_dtype).view(p.runtime_shape)
                    else:
                        dst = dev_buf[d_off : d_off + out_nbytes]
                        if not bulk_copied:
                            if binding.needs_cpu_cast:
                                src = staged_buf[sub_staged : sub_staged + out_nbytes]
                                sub_staged += align_up(out_nbytes)
                            else:
                                src = raw_buf[r_off : r_off + p.disk_nbytes]
                            dst.copy_(src)
                        t = dst.view(p.runtime_dtype).view(p.runtime_shape)
                    actuals[p.attr_name] = t
                else:
                    src_cpu = p.resident_cpu
                    if dev_buf is None:
                        actuals[p.attr_name] = src_cpu
                    else:
                        nbytes = src_cpu.nbytes
                        if nbytes > 0:
                            dst = dev_buf[d_off : d_off + nbytes].view(src_cpu.dtype).view(src_cpu.shape)
                            dst.copy_(src_cpu)
                            actuals[p.attr_name] = dst
                        else:
                            actuals[p.attr_name] = src_cpu.to(device=device)
                    if binding.needs_cpu_cast and src_cpu is not None:
                        sub_staged += align_up(src_cpu.nbytes)

            qt = QuantizedTensor.__tensor_unflatten__(actuals, binding.qt_ctx, 0, 0)
            return self._apply_lora_if_needed(binding, qt) if apply_lora else qt

        p = binding.pieces[0]
        out_nbytes = math.prod(p.runtime_shape) * p.runtime_dtype.itemsize
        if dev_buf is None:
            if binding.needs_cpu_cast:
                src = staged_buf[binding.staged_offset : binding.staged_offset + out_nbytes]
            else:
                src = raw_buf[binding.piece_raw_offsets[0] : binding.piece_raw_offsets[0] + out_nbytes]
            tensor = src.view(p.runtime_dtype).view(p.runtime_shape)
        else:
            dst = dev_buf[binding.device_offset : binding.device_offset + out_nbytes]
            if not bulk_copied:
                if binding.needs_cpu_cast:
                    src = staged_buf[binding.staged_offset : binding.staged_offset + out_nbytes]
                else:
                    src = raw_buf[binding.piece_raw_offsets[0] : binding.piece_raw_offsets[0] + out_nbytes]
                dst.copy_(src)
            tensor = dst.view(p.runtime_dtype).view(p.runtime_shape)

        return self._apply_lora_if_needed(binding, tensor) if apply_lora else tensor

    def _materialize_binding_standalone(self, binding: DiskParamBinding, device: torch.device) -> torch.Tensor:
        """Read a single binding directly into its own allocated tensor on *device* (for resident tier)."""
        if binding.is_quantized:
            cpu_actuals: dict[str, torch.Tensor] = {}
            for p in binding.pieces:
                if p.disk_slice is not None:
                    raw = torch.empty((p.disk_nbytes,), dtype=torch.uint8, device="cpu")
                    if p.disk_nbytes > 0:
                        self.file_pool.read_batch(
                            [(p.disk_slice.path, p.disk_slice.offset + p.slice_byte_offset, raw.data_ptr(), p.disk_nbytes)],
                            executor=self._io_executor,
                        )
                    t = raw.view(p.disk_dtype).view(p.disk_shape)
                    if p.disk_dtype != p.runtime_dtype:
                        t = t.view(p.runtime_dtype) if p.disk_dtype.itemsize == p.runtime_dtype.itemsize else t.to(dtype=p.runtime_dtype)
                    if tuple(t.shape) != p.runtime_shape:
                        t = t.reshape(p.runtime_shape)
                    cpu_actuals[p.attr_name] = t
                else:
                    cpu_actuals[p.attr_name] = p.resident_cpu

            if binding.needs_cpu_dequant:
                qt_cpu = QuantizedTensor.__tensor_unflatten__(cpu_actuals, binding.qt_ctx, 0, 0)
                dequant = qt_cpu.dequantize()
                if dequant.dtype != binding.compute_dtype:
                    dequant = dequant.to(dtype=binding.compute_dtype)
                num_experts = getattr(binding.module, "num_experts", None)
                if num_experts is not None and dequant.ndim == 2:
                    dequant = dequant.view(num_experts, binding.module.out_features, binding.module.in_features)
                tensor = dequant.to(device=device)
            else:
                dev_actuals = {k: v.to(device=device) for k, v in cpu_actuals.items()}
                tensor = QuantizedTensor.__tensor_unflatten__(dev_actuals, binding.qt_ctx, 0, 0)
            return self._apply_lora_if_needed(binding, tensor)

        p = binding.pieces[0]
        raw = torch.empty((p.disk_nbytes,), dtype=torch.uint8, device="cpu")
        if p.disk_nbytes > 0:
            self.file_pool.read_batch(
                [(p.disk_slice.path, p.disk_slice.offset + p.slice_byte_offset, raw.data_ptr(), p.disk_nbytes)],
                executor=self._io_executor,
            )
        t = raw.view(p.disk_dtype).view(p.disk_shape)
        if p.transpose_2d:
            t = t.transpose(0, 1).contiguous()
        if t.dtype != p.runtime_dtype:
            t = t.to(dtype=p.runtime_dtype)
        if tuple(t.shape) != p.runtime_shape:
            t = t.reshape(p.runtime_shape)
        tensor = t.to(device=device)
        return self._apply_lora_if_needed(binding, tensor)

    def _materialize_group_resident(self, group: StreamGroup, device: torch.device) -> int:
        """Load *group* into resident per-binding tensors via the reused CPU staging buffer.

        Moves weights to *device* (MPS) BEFORE applying LoRAs so dequantize, LoRA matmul,
        and requantize_from_float all execute on the GPU instead of CPU. Returns total
        resident bytes bound.
        """
        raw_buf, staged_buf = self._read_group_to_cpu(group, cpu_slot=0)
        group.resident_tensors.clear()
        total_bytes = 0
        for b in group.bindings:
            cpu_tensor = self._materialize_binding_from_cpu(
                b, raw_buf, staged_buf, dev_buf=None, bulk_copied=False, apply_lora=False
            )
            if device.type == "cpu":
                if isinstance(cpu_tensor, QuantizedTensor):
                    inner_names, qt_ctx = cpu_tensor.__tensor_flatten__()
                    cloned = {a: _get_inner_tensor(cpu_tensor, a).clone() for a in inner_names}
                    tensor = QuantizedTensor.__tensor_unflatten__(cloned, qt_ctx, 0, 0)
                else:
                    tensor = cpu_tensor.clone()
            else:
                if isinstance(cpu_tensor, QuantizedTensor):
                    inner_names, qt_ctx = cpu_tensor.__tensor_flatten__()
                    dev_actuals = {a: _get_inner_tensor(cpu_tensor, a).to(device=device) for a in inner_names}
                    tensor = QuantizedTensor.__tensor_unflatten__(dev_actuals, qt_ctx, 0, 0)
                else:
                    tensor = cpu_tensor.to(device=device)
            # Apply LoRA on target device (MPS) and re-quantize QuantizedTensor back to INT8/layout.
            tensor = self._apply_lora_if_needed(b, tensor)
            b.bind_tensor(tensor)
            group.resident_tensors.append(tensor)
            total_bytes += _tensor_footprint_bytes(tensor)
        return total_bytes

    def _on_group_pre_forward(self, group: StreamGroup) -> None:
        comfy.model_management.throw_exception_if_processing_interrupted()
        if group.is_resident:
            if group.next_group is not None and not group.next_group.is_resident:
                self._schedule_prefetch(group.next_group)
            return

        if self._active_stack:
            prev_group, _ = self._active_stack[-1]
            if prev_group is not group and not self._is_descendant(group.hook_module, prev_group.hook_module):
                self._release_active_stack()

        raw_buf = None
        staged_buf = None
        prefetched_cpu_slot: int | None = None
        pending = self._pending_prefetch
        if pending is not None:
            self._pending_prefetch = None
            pred_id, pred_slot, fut = pending
            if pred_id == group.group_id:
                raw_buf, staged_buf = fut.result()
                prefetched_cpu_slot = pred_slot
                self._stats_prefetch_hits += 1
            else:
                try:
                    fut.result()
                except Exception:
                    pass

        if self._device is not None and self._device.type == "cpu" and prefetched_cpu_slot is not None:
            slot = prefetched_cpu_slot
            dev_buf = None
        else:
            slot, dev_buf = self._arena.acquire_device_slot(group.device_bytes)

        if raw_buf is None and staged_buf is None:
            raw_buf, staged_buf = self._read_group_to_cpu(group, cpu_slot=slot)

        bulk_copied = False
        if dev_buf is not None and group.direct_bulk_copy:
            dev_buf[: group.device_bytes].copy_(raw_buf[: group.device_bytes])
            bulk_copied = True

        for b in group.bindings:
            tensor = self._materialize_binding_from_cpu(b, raw_buf, staged_buf, dev_buf, bulk_copied)
            b.bind_tensor(tensor)

        self._active_stack.append((group, slot))
        self._stats_blocks_streamed += 1

        if group.next_group is not None and not group.next_group.is_resident:
            self._schedule_prefetch(group.next_group)

    def _on_group_post_forward(self, group: StreamGroup) -> None:
        if group.is_resident:
            if self._guard is not None and (group.group_id & 3) == 3:
                evict_bytes = self._guard.check_and_trim()
                if evict_bytes > 0 and self._resident_groups:
                    self._demote_resident_groups(evict_bytes)
            return
        slot = -1
        for i in range(len(self._active_stack) - 1, -1, -1):
            if self._active_stack[i][0] is group:
                _, slot = self._active_stack.pop(i)
                break
        if slot >= 0:
            self._arena.mark_slot_done(slot)
        for b in group.bindings:
            b.restore_meta()

        if self._guard is not None:
            evict_bytes = self._guard.check_and_trim()
            if evict_bytes > 0 and self._resident_groups:
                self._demote_resident_groups(evict_bytes)

    def _release_active_stack(self) -> None:
        while self._active_stack:
            grp, slot = self._active_stack.pop()
            if self._arena is not None and slot >= 0:
                self._arena.mark_slot_done(slot)
            for b in grp.bindings:
                b.restore_meta()

    @staticmethod
    def _is_descendant(child: nn.Module, parent: nn.Module) -> bool:
        for sub in parent.modules():
            if sub is child:
                return True
        return False

    def _demote_resident_groups(self, target_bytes: int) -> int:
        freed = 0
        demoted = 0
        pinned: list[StreamGroup] = []
        while freed < target_bytes and self._resident_groups:
            grp = self._resident_groups.pop()
            if not grp.is_resident:
                continue
            if grp.pinned:
                pinned.append(grp)
                continue
            grp.is_resident = False
            grp.resident_tensors.clear()
            for b in grp.bindings:
                b.restore_meta()
                # Prevent ASFP8_INT8_DEQUANT from mutating newly streamed transient weights.
                if not hasattr(b.module, "_asfp8_deq_done"):
                    b.module._asfp8_deq_done = True
                    b.module._apple_streamer_marked_deq = True
            if self._device is not None:
                self._attach_streamed_lora_hooks_for_group(grp, self._device)
            freed += grp.device_bytes
            demoted += 1
        self._resident_groups.extend(reversed(pinned))
        if demoted > 0:
            if self._device is not None:
                empty_device_cache(self._device)
            logger.info(
                "[AppleSilicon-int8-Fast/streamer] Demoted %d resident blocks (%.2f GB) back to SSD streaming.",
                demoted,
                freed / (1024 ** 3),
            )
        return freed

    def promote_streamed_groups(self, max_bytes: int | None = None) -> int:
        """Pin streamed groups back into memory while the live budget allows; return bytes pinned.

        The inverse of _demote_resident_groups(). Blocks demoted to make room for another model
        (a text encoder, a VAE decode) or by the pressure guard would otherwise stay on SSD for
        every later run of this load. Uses the same live check as activate(). Call only between
        runs, never from inside a forward pass.
        """
        with self._lock:
            if self._device is None or self._guard is None or not self._is_active:
                return 0
            candidates = [g for g in self.all_groups if not g.is_resident and g.device_bytes > 0]
            if not candidates:
                return 0
            self._cancel_pending_prefetch()
            self._release_active_stack()

            arena_live = self._arena is not None and self._arena.allocated_bytes() > 0
            arena_reserve = 0 if arena_live else self.estimated_arena_bytes()
            limit = None if max_bytes is None or max_bytes <= 0 else int(max_bytes)
            # A later partial load must respect the same block cap as activate().
            cap_gb = self._resident_gb()
            if cap_gb >= 0:
                used = sum(g.device_bytes for g in self._resident_groups if g.is_resident)
                remaining = int(cap_gb * (1024 ** 3)) - used
                if remaining <= 0:
                    return 0
                limit = remaining if limit is None else min(limit, remaining)
            pinned = 0
            promoted = 0
            for grp in candidates:
                if limit is not None and pinned + grp.device_bytes > limit:
                    break
                if grp.device_bytes > self._guard.safe_resident_budget_bytes(-1.0, arena_reserve):
                    break
                pinned += max(grp.device_bytes, self._materialize_group_resident(grp, self._device))
                grp.is_resident = True
                self._resident_groups.append(grp)
                promoted += 1

            if promoted:
                if not any(not g.is_resident for g in self.all_groups) and self._arena is not None:
                    self._arena.release()
                logger.info(
                    "[AppleSilicon-int8-Fast/streamer] Re-pinned %d streamed blocks (%.2f GB); %d still stream from SSD.",
                    promoted,
                    pinned / (1024 ** 3),
                    sum(1 for g in self.all_groups if not g.is_resident),
                )
            return pinned

    def _install_row_gather_embeddings(self, device: torch.device, direct: set[int] = frozenset()) -> None:
        for binding in self.row_gather_embeddings:
            mod = binding.module
            # Both cases require a full table only for this activation.
            if id(binding) in direct or binding.full_key in self._patches:
                self._plan_binding(binding, device)
                binding.bind_tensor(self._materialize_binding_standalone(binding, device))
                self._direct_resident.append(binding)
                continue

            orig_forward = mod.forward
            file_pool = self.file_pool

            if binding.is_quantized:
                qdata_piece = next(p for p in binding.pieces if p.attr_name == "_qdata")
                scale_piece = next((p for p in binding.pieces if p.attr_name.endswith("scale")), None)
                orig_params = binding.orig_meta_obj._params
                layout_cls = get_layout_class(mod.layout_type)

                def _make_int8_row_forward(q_ds, s_piece, base_params, l_cls, fp):
                    def _row_forward(input, out_dtype=None):
                        flat_idx = input.reshape(-1)
                        q_rows = fp.read_embedding_rows(q_ds, flat_idx).to(device=input.device)
                        if s_piece is None:
                            row_scale = torch.ones((), dtype=torch.float32, device=input.device)
                        elif s_piece.disk_slice is not None and len(s_piece.disk_shape) >= 2:
                            row_scale = fp.read_embedding_rows(s_piece.disk_slice, flat_idx).to(
                                device=input.device, dtype=torch.float32
                            )
                        elif s_piece.disk_slice is not None:
                            row_scale = fp.read_tensor(s_piece.disk_slice).to(device=input.device, dtype=torch.float32)
                        else:
                            sc = s_piece.resident_cpu
                            if sc.ndim >= 2:
                                row_scale = sc[flat_idx.to(device="cpu")].to(device=input.device, dtype=torch.float32)
                            else:
                                row_scale = sc.to(device=input.device, dtype=torch.float32)
                        row_params = dataclasses.replace(base_params, scale=row_scale)
                        out = l_cls.dequantize_embedding(
                            q_rows,
                            row_params,
                            torch.arange(flat_idx.numel(), device=input.device),
                        )
                        out = out.view(*input.shape, out.shape[-1])
                        return out if out_dtype is None else out.to(dtype=out_dtype)

                    return _row_forward

                mod.forward = _make_int8_row_forward(qdata_piece.disk_slice, scale_piece, orig_params, layout_cls, file_pool)
                self._wrapped_embeddings.append((mod, orig_forward))
                continue

            piece = binding.pieces[0]
            disk_slice = piece.disk_slice
            default_dtype = piece.runtime_dtype

            def _make_row_forward(ds, fp, d_dtype):
                def _row_forward(input, out_dtype=None):
                    rows = fp.read_embedding_rows(ds, input)
                    target_dtype = out_dtype if out_dtype is not None else d_dtype
                    if not device_supports_dtype(input.device, target_dtype):
                        target_dtype = _select_safe_compute_dtype(input.device, torch.float32)
                    if rows.dtype != target_dtype:
                        rows = rows.to(dtype=target_dtype)
                    return rows.to(device=input.device)

                return _row_forward

            mod.forward = _make_row_forward(disk_slice, file_pool, default_dtype)
            self._wrapped_embeddings.append((mod, orig_forward))

    def _remove_hooks(self) -> None:
        for handle in self._hooks:
            try:
                handle.remove()
            except Exception:
                pass
        self._hooks.clear()
        for handle in self._lora_hooks:
            try:
                handle.remove()
            except Exception:
                pass
        self._lora_hooks.clear()
        for mod, had_ff, prev_ff in reversed(self._lora_force_forward_backups):
            if had_ff:
                mod.comfy_force_forward = prev_ff
            elif "comfy_force_forward" in mod.__dict__:
                del mod.__dict__["comfy_force_forward"]
        self._lora_force_forward_backups.clear()
        self._streamed_lora_hook_keys.clear()
        for mod, orig_forward in self._wrapped_embeddings:
            mod.forward = orig_forward
        self._wrapped_embeddings.clear()

    def _move_non_disk_tensors(self, device: torch.device) -> int:
        """Move small preloaded CPU parameters and buffers to *device*, applying any LoRA patches."""
        moved_bytes = 0
        disk_ids = {(id(b.module), b.param_name, b.is_buffer) for b in self.bindings}
        self._small_cpu_backups.clear()

        for mod_name, module in self.model.named_modules():
            for pname, param in list(module._parameters.items()):
                if param is None or param.is_meta:
                    continue
                if (id(module), pname, False) in disk_ids:
                    continue
                full_key = f"{mod_name}.{pname}" if mod_name else pname
                patches = self._patches.get(full_key)
                if param.device == device and not patches:
                    moved_bytes += _tensor_footprint_bytes(param)
                    continue
                self._small_cpu_backups.append((module, pname, False, param))
                orig_qt = None
                target = param
                if isinstance(param, QuantizedTensor):
                    inner_names, qt_ctx = param.__tensor_flatten__()
                    inners = [(a, _get_inner_tensor(param, a)) for a in inner_names]
                    if all(device_supports_dtype(device, t.dtype) for _, t in inners):
                        dev_actuals = {a: t.to(device=device) for a, t in inners}
                        target = QuantizedTensor.__tensor_unflatten__(dev_actuals, qt_ctx, 0, 0)
                        if patches:
                            orig_qt = target
                            target = target.dequantize()
                    else:
                        target = param.dequantize().to(device=device)
                else:
                    if not device_supports_dtype(device, param.dtype):
                        dt = _select_safe_compute_dtype(device, self.default_compute_dtype or torch.bfloat16)
                        target = param.to(device=device, dtype=dt)
                    elif param.device != device:
                        target = param.to(device=device)

                if patches:
                    orig_dtype = target.dtype
                    compute_dtype = self.default_compute_dtype or orig_dtype
                    if compute_dtype not in (torch.float16, torch.bfloat16, torch.float32):
                        compute_dtype = torch.bfloat16
                    work = target.to(dtype=compute_dtype, copy=True)
                    patched = comfy.lora.calculate_weight(patches, work, full_key, intermediate_dtype=compute_dtype)
                    if orig_qt is not None and hasattr(orig_qt, "requantize_from_float") and tuple(patched.shape) == tuple(orig_qt.shape):
                        try:
                            seed = comfy.utils.string_to_seed(full_key)
                            target = orig_qt.requantize_from_float(
                                patched, scale="recalculate", stochastic_rounding=seed, inplace_ops=True
                            )
                            if target.dtype != orig_qt.dtype:
                                target = target.to(orig_qt.dtype)
                        except Exception:
                            target = patched
                    else:
                        if patched.dtype != orig_dtype and device_supports_dtype(device, orig_dtype):
                            patched = comfy.float.stochastic_rounding(
                                patched,
                                orig_dtype,
                                seed=comfy.utils.string_to_seed(full_key),
                            )
                        target = patched

                module._parameters[pname] = nn.Parameter(target, requires_grad=False)
                moved_bytes += _tensor_footprint_bytes(target)

            for bname, buf in list(module._buffers.items()):
                if buf is None or buf.is_meta:
                    continue
                if (id(module), bname, True) in disk_ids:
                    continue
                if buf.device == device:
                    moved_bytes += buf.nbytes
                    continue
                self._small_cpu_backups.append((module, bname, True, buf))
                target = buf.to(device=device)
                module._buffers[bname] = target
                moved_bytes += target.nbytes

        return moved_bytes

    def _restore_non_disk_tensors(self) -> None:
        for module, name, is_buffer, orig in self._small_cpu_backups:
            if is_buffer:
                module._buffers[name] = orig
            else:
                module._parameters[name] = orig
        self._small_cpu_backups.clear()

    def total_disk_bytes(self) -> int:
        return sum(b.disk_total_bytes() for b in self.bindings)

    def estimated_arena_bytes(self, slots: int | None = None) -> int:
        if not self.all_groups:
            return 0
        max_raw = max((g.raw_bytes for g in self.all_groups), default=0)
        max_staged = max((g.staged_bytes for g in self.all_groups), default=0)
        max_dev = max((g.device_bytes for g in self.all_groups), default=0)
        n_slots = self.config.mps_buffer_slots if slots is None else slots
        n_slots = max(1, min(2, int(n_slots)))
        if self._device is not None and self._device.type == "cpu":
            return n_slots * (max_raw + max_staged)
        return max_raw + max_staged + n_slots * max_dev

    def resident_bytes(self) -> int:
        total = sum(g.device_bytes for g in self._resident_groups if g.is_resident)
        total += sum(b.device_bytes for b in self._direct_resident)
        if self._core_resident_active:
            total += sum(b.device_bytes for b in self.core_resident_bindings)
        return total

    def live_working_set_bytes(self) -> int:
        arena_bytes = self._arena.allocated_bytes() if self._arena is not None else self.estimated_arena_bytes()
        small_bytes = sum(t.nbytes for _, _, _, t in self._small_cpu_backups)
        return self.resident_bytes() + arena_bytes + small_bytes

    def memory_needed_bytes(self, lora_bytes: int = 0, bypass_lora_bytes: int = 0) -> int:
        """Free memory activate() needs to pin as much of the model as it may, plus its reserves.

        That is the whole model (or the AS_STREAM_RESIDENT_GB cap), the streaming buffers when
        part of it will stream, and the OS, activation and LoRA reserves of plan_memory_budget.
        With this much free the model loads exactly as it would with every other model unloaded.
        """
        model = max(self.total_disk_bytes(), sum(g.device_bytes for g in self.all_groups))
        cap = self._resident_gb()
        resident = model if cap is None or cap < 0 else min(model, int(cap * (1024 ** 3)))
        arena = 0
        if resident < model:
            arena = self.estimated_arena_bytes()
            if arena <= 0:  # groups not sized yet (before the first activate): estimate from disk
                largest = max(
                    (sum(b.disk_total_bytes() for b in g.bindings) for g in self.all_groups), default=0
                )
                arena = largest * (1 + max(1, min(2, int(self.config.mps_buffer_slots))))
        _os, _act, _lora, pin_free = compute_reserves(
            model_bytes=model,
            lora_bytes=lora_bytes,
            bypass_lora_bytes=bypass_lora_bytes,
            total_ram_bytes=psutil.virtual_memory().total,
            role=self.config.role,
            min_free_override_gb=self.config.min_free_ram_gb,
        )
        return resident + arena + pin_free

    def activate(
        self,
        device: torch.device,
        patches: dict[str, list] | None = None,
        force_cast_weights: bool = False,
        lora_bytes: int = 0,
        bypass_lora_bytes: int = 0,
    ) -> int:
        """Arm streaming hooks, load core/resident weights onto *device*, and allocate arena."""
        with self._lock:
            self.deactivate(release_arena=False)
            self._device = device
            self._patches = patches or {}
            self._ensure_executors()
            self._plan_groups(device)

            # Set comfy_cast_weights when compute dtype override is active (e.g. CLIP float32).
            for m in self.model.modules():
                if hasattr(m, "comfy_cast_weights"):
                    if force_cast_weights:
                        if not hasattr(m, "prev_comfy_cast_weights"):
                            m.prev_comfy_cast_weights = m.comfy_cast_weights
                        m.comfy_cast_weights = True
                    m.comfy_force_cast_weights = force_cast_weights

            # 1. Move small preloaded tensors/buffers to device.
            small_bytes = self._move_non_disk_tensors(device)

            # 2. Load core resident disk-backed weights (small non-block projections, direct-access heads).
            core_bytes = 0
            for b in self.core_resident_bindings:
                tensor = self._materialize_binding_standalone(b, device)
                b.bind_tensor(tensor)
                core_bytes += _tensor_footprint_bytes(tensor)
            self._core_resident_active = True

            # 3. Install row-gathering Embedding hooks for giant embedding tables.
            direct = self._direct_read_ids() if self.generating else frozenset()
            self._install_row_gather_embeddings(device, direct)
            core_bytes += sum(b.device_bytes for b in self._direct_resident)

            # 4. Plan Unified RAM usage & free-headroom from (model + LoRA + system RAM).
            vm = psutil.virtual_memory()
            total_groups_bytes = sum(g.device_bytes for g in self.all_groups)
            model_bytes = total_groups_bytes + core_bytes + small_bytes

            mps_rec_max = 0
            mps_driver = 0
            mps_alloc_limit = None
            if device.type == "mps":
                fn = getattr(torch.mps, "recommended_max_memory", None)
                mps_rec_max = int(fn()) if callable(fn) else int(vm.total * 0.75)
                if hasattr(torch.mps, "driver_allocated_memory"):
                    mps_driver = int(torch.mps.driver_allocated_memory())
                elif hasattr(torch.mps, "current_allocated_memory"):
                    mps_driver = int(torch.mps.current_allocated_memory())
                mps_alloc_limit = _query_mps_allocator_limit()

            slots_override = self.config.mps_buffer_slots if self.config.mps_buffer_slots in (1, 2) else None
            arena_est = self.estimated_arena_bytes(slots=slots_override or (1 if vm.total / (1024 ** 3) <= 16.5 else 2))

            plan = plan_memory_budget(
                model_bytes=model_bytes,
                lora_bytes=lora_bytes,
                bypass_lora_bytes=bypass_lora_bytes,
                total_ram_bytes=vm.total,
                available_ram_bytes=vm.available,
                mps_recommended_max=mps_rec_max,
                mps_driver_bytes=mps_driver,
                mps_allocator_limit=mps_alloc_limit,
                arena_bytes=arena_est,
                role=self.config.role,
                requested_resident_gb=self._resident_gb(),
                min_free_override_gb=self.config.min_free_ram_gb,
                stream_threshold_gb=self.config.stream_threshold_gb,
                mps_slots_override=slots_override,
            )
            self.last_budget_plan = plan

            eff_slots = plan.recommended_slots
            if self._arena is None or self._arena.device != device or self._arena.num_device_slots != eff_slots:
                if self._arena is not None:
                    self._arena.release()
                self._arena = PingPongArena(device, num_device_slots=eff_slots)

            self._guard = MemoryPressureGuard(
                device,
                min_free_ram_gb=plan.runtime_min_free_bytes / (1024 ** 3),
                pin_free_reserve_bytes=plan.pin_free_reserve_bytes,
                mps_pin_reserve_bytes=plan.activation_reserve_bytes + int(bypass_lora_bytes * 1.15),
                mps_trim_ceiling_bytes=plan.mps_trim_ceiling_bytes,
                mps_evict_ceiling_bytes=plan.mps_evict_ceiling_bytes,
            )

            arena_reserve = 0 if not plan.should_stream else self.estimated_arena_bytes(slots=eff_slots)
            remaining = plan.max_resident_bytes
            self._resident_groups.clear()

            for grp in self.all_groups:
                grp.has_patches = any(b.full_key in self._patches for b in grp.bindings)
                force_promote = False
                for b in grp.bindings:
                    if b.full_key in self._patches:
                        if comfy.lora.calculate_shape(self._patches[b.full_key], b.orig_meta_obj, b.full_key) != b.orig_meta_obj.shape:
                            force_promote = True
                            break

                grp.pinned = any(id(b) in direct for b in grp.bindings)
                can_pin = False
                if force_promote or grp.pinned:
                    can_pin = True
                elif grp.device_bytes > 0 and grp.device_bytes <= remaining:
                    live_room = self._guard.safe_resident_budget_bytes(-1.0, arena_reserve)
                    can_pin = grp.device_bytes <= live_room

                if can_pin:
                    if force_promote:
                        grp.resident_tensors.clear()
                        actual_bytes = 0
                        for b in grp.bindings:
                            tensor = self._materialize_binding_standalone(b, device)
                            b.bind_tensor(tensor)
                            grp.resident_tensors.append(tensor)
                            actual_bytes += _tensor_footprint_bytes(tensor)
                    else:
                        actual_bytes = self._materialize_group_resident(grp, device)
                    grp.is_resident = True
                    self._resident_groups.append(grp)
                    if not force_promote:
                        remaining = max(0, remaining - max(grp.device_bytes, actual_bytes))
                else:
                    grp.is_resident = False
                    for b in grp.bindings:
                        b.restore_meta()

            # 5. Install forward pre/post hooks on every group using weakrefs so dropping
            #    a patcher (e.g. via fast /free) breaks cycles and frees MPS buffers immediately.
            self_ref = weakref.ref(self)
            for grp in self.all_groups:
                if not grp.is_resident:
                    for b in grp.bindings:
                        if not hasattr(b.module, "_asfp8_deq_done"):
                            b.module._asfp8_deq_done = True
                            b.module._apple_streamer_marked_deq = True
                    # Attach lightweight additive LoRA hooks for streamed INT8/quantized Linear layers.
                    self._attach_streamed_lora_hooks_for_group(grp, device)

                def _pre(_m, _inp, g=grp, ref=self_ref):
                    eng = ref()
                    if eng is not None:
                        eng._on_group_pre_forward(g)

                def _post(_m, _inp, _out, g=grp, ref=self_ref):
                    eng = ref()
                    if eng is not None:
                        eng._on_group_post_forward(g)

                self._hooks.append(grp.hook_module.register_forward_pre_hook(_pre))
                self._hooks.append(grp.hook_module.register_forward_hook(_post))

            max_streamed_dev = max((g.device_bytes for g in self.all_groups if not g.is_resident), default=0)
            if max_streamed_dev > 0:
                arena_needed = self.estimated_arena_bytes(slots=eff_slots)
                live_room = self._guard.safe_resident_budget_bytes(-1.0, 0)
                if arena_needed > live_room and self._resident_groups:
                    self._demote_resident_groups(arena_needed - live_room)
                self._arena.ensure_device_slots(max_streamed_dev)
            elif self._arena is not None:
                self._arena.release()

            self._guard.reset_swap_baseline()

            self._stats_blocks_streamed = 0
            self._stats_prefetch_hits = 0
            self._stats_bytes_read = 0
            self._stats_io_seconds = 0.0

            streamed_count = sum(1 for g in self.all_groups if not g.is_resident)
            resident_count = len(self._resident_groups)
            streamed_bytes = sum(g.device_bytes for g in self.all_groups if not g.is_resident)
            resident_blk_bytes = sum(g.device_bytes for g in self._resident_groups)

            logger.info(
                "[AppleSilicon-int8-Fast/streamer] Armed %s on %s (model=%.2f GB, lora=%.2f GB, RAM=%.0f GB): "
                "%d streamed blocks (%.2f GB on SSD), %d resident blocks (%.2f GB), "
                "core+small=%.1f MB, arena=%.2f GB (%d %s slots), "
                "reserve=%.1f GB (os=%.1f + act=%.1f + lora=%.1f GB), "
                "F_NOCACHE=%s, prefetch=%s, io_threads=%d, streamed_lora_hooks=%d",
                self.model.__class__.__name__,
                device,
                model_bytes / (1024 ** 3),
                lora_bytes / (1024 ** 3),
                vm.total / (1024 ** 3),
                streamed_count,
                streamed_bytes / (1024 ** 3),
                resident_count,
                resident_blk_bytes / (1024 ** 3),
                (small_bytes + core_bytes) / (1024 ** 2),
                self._arena.allocated_bytes() / (1024 ** 3),
                eff_slots,
                device.type.upper(),
                plan.pin_free_reserve_bytes / (1024 ** 3),
                plan.os_reserve_bytes / (1024 ** 3),
                plan.activation_reserve_bytes / (1024 ** 3),
                plan.lora_reserve_bytes / (1024 ** 3),
                "ON" if self.config.use_nocache else "OFF",
                "ON" if self.config.async_prefetch else "OFF",
                self.config.io_threads,
                len(self._lora_hooks),
            )
            self._is_active = True
            self._armed_for_generation = self.generating
            return self.live_working_set_bytes()

    @property
    def is_active(self) -> bool:
        return self._is_active

    def _ensure_root_guard_hooks(self) -> None:
        """Install persistent root forward pre-hooks that auto-reactivate if evicted mid-run."""
        if self._root_guard_hooks:
            return
        targets: list[nn.Module] = []
        seen: set[int] = set()
        for candidate in (
            self.model,
            getattr(self.model, "diffusion_model", None),
            getattr(self.model, "transformer", None),
        ):
            if isinstance(candidate, nn.Module) and id(candidate) not in seen:
                seen.add(id(candidate))
                targets.append(candidate)

        eng_ref = weakref.ref(self)

        def _guard_pre(_module, _inp, ref=eng_ref):
            eng = ref()
            if eng is not None and not eng._is_active:
                eng._reactivate_after_eviction()

        for mod in targets:
            self._root_guard_hooks.append(mod.register_forward_pre_hook(_guard_pre))

    def _remove_root_guard_hooks(self) -> None:
        for h in self._root_guard_hooks:
            try:
                h.remove()
            except Exception:
                pass
        self._root_guard_hooks.clear()

    def _reactivate_after_eviction(self) -> None:
        """Re-arm the streaming engine if ComfyUI evicted it mid-sampling (e.g. during a preview decode)."""
        if self._is_active or self._reactivating:
            return
        patcher = self._last_patcher_ref() if self._last_patcher_ref is not None else None
        if patcher is None:
            return
        self._reactivating = True
        try:
            logger.warning(
                "[AppleSilicon-int8-Fast/streamer] %s was evicted mid-run; re-activating on %s.",
                self.model.__class__.__name__,
                patcher.load_device,
            )
            patcher.patch_model(device_to=patcher.load_device, load_weights=True, force_patch_weights=False)
            loaded_entry = comfy.model_management.LoadedModel(patcher)
            if loaded_entry not in comfy.model_management.current_loaded_models:
                loaded_entry.real_model = weakref.ref(patcher.model)
                loaded_entry.model_finalizer = weakref.finalize(
                    patcher.model, comfy.model_management.cleanup_models
                )
                loaded_entry.model_finalizer.atexit = False
                comfy.model_management.current_loaded_models.insert(0, loaded_entry)
        finally:
            self._reactivating = False

    def cleanup_after_run(self) -> None:
        """Called after each sampling / encoding run (including on Cancel/error)."""
        with self._lock:
            self._cancel_pending_prefetch()
            self._release_active_stack()
            if self._arena is not None:
                self._arena.wait_all()
            if self._stats_blocks_streamed > 0 and self._stats_io_seconds > 0:
                bw_gbs = (self._stats_bytes_read / (1024 ** 3)) / self._stats_io_seconds
                logger.info(
                    "[AppleSilicon-int8-Fast/streamer] Run stats (%s): %d blocks streamed (%d prefetch hits), "
                    "%.2f GB read from SSD in %.2fs (%.2f GB/s effective)",
                    self.model.__class__.__name__,
                    self._stats_blocks_streamed,
                    self._stats_prefetch_hits,
                    self._stats_bytes_read / (1024 ** 3),
                    self._stats_io_seconds,
                    bw_gbs,
                )
                self._stats_blocks_streamed = 0
                self._stats_prefetch_hits = 0
                self._stats_bytes_read = 0
                self._stats_io_seconds = 0.0
            if self._device is not None:
                empty_device_cache(self._device)

    def deactivate(self, release_arena: bool = True) -> None:
        """Restore all disk-backed weights to zero-byte meta tensors and release MPS buffers."""
        with self._lock:
            self._is_active = False
            self._armed_for_generation = False
            self._cancel_pending_prefetch()
            self._release_active_stack()
            self._remove_hooks()

            for b in self._direct_resident:
                b.restore_meta()
            self._direct_resident.clear()

            for grp in self._resident_groups:
                grp.is_resident = False
                grp.resident_tensors.clear()
                for b in grp.bindings:
                    b.restore_meta()
            self._resident_groups.clear()

            if self._core_resident_active:
                for b in self.core_resident_bindings:
                    b.restore_meta()
                self._core_resident_active = False

            self._restore_non_disk_tensors()

            for m in self.model.modules():
                if hasattr(m, "prev_comfy_cast_weights"):
                    m.comfy_cast_weights = m.prev_comfy_cast_weights
                    del m.prev_comfy_cast_weights
                if getattr(m, "_apple_streamer_marked_deq", False):
                    if hasattr(m, "_asfp8_deq_done"):
                        del m._asfp8_deq_done
                    del m._apple_streamer_marked_deq

            if release_arena and self._arena is not None:
                self._arena.release()

            if self._device is not None:
                empty_device_cache(self._device)

    def shutdown(self) -> None:
        self._remove_root_guard_hooks()
        self._last_patcher_ref = None
        self.deactivate(release_arena=True)
        if self._prefetch_executor is not None:
            self._prefetch_executor.shutdown(wait=False)
            self._prefetch_executor = None
        if self._io_executor is not None:
            self._io_executor.shutdown(wait=False)
            self._io_executor = None
        self.file_pool.close()

    def __del__(self):
        try:
            self.shutdown()
        except Exception:
            pass


class StreamingModelPatcher(comfy.model_patcher.ModelPatcher):
    """ComfyUI ModelPatcher subclass that streams weights directly from SSD on demand.

    Overrides full-model GPU movement so ComfyUI's VRAMState.SHARED path on Apple Silicon
    never copies multi-gigabyte models into unified RAM or Metal wired memory all at once.
    """

    def __init__(
        self,
        model: nn.Module,
        load_device: torch.device,
        offload_device: torch.device,
        stream_engine: StreamingEngine,
        stream_config: StreamConfig,
        size: int = 0,
        weight_inplace_update: bool = False,
    ):
        self.stream_engine = stream_engine
        self.stream_config = stream_config
        super().__init__(
            model=model,
            load_device=load_device,
            offload_device=offload_device,
            size=size,
            weight_inplace_update=weight_inplace_update,
            fast_disk=True,
        )
        self._binding_by_key: dict[str, DiskParamBinding] = {b.full_key: b for b in stream_engine.bindings}

    def is_dynamic(self) -> bool:
        return False

    def model_size(self) -> int:
        est = self.stream_engine.live_working_set_bytes()
        if est > 0:
            return est
        return max(self.stream_engine.estimated_arena_bytes(), 256 * 1024 * 1024)

    def loaded_size(self) -> int:
        return self.model.model_loaded_weight_memory

    def clone(self, disable_dynamic=False, model_override=None, force_deepcopy=False):
        if model_override is None:
            model_override = self.get_clone_model_override()

        n = StreamingModelPatcher(
            model=model_override[0],
            load_device=self.load_device,
            offload_device=self.offload_device,
            stream_engine=self.stream_engine,
            stream_config=self.stream_config,
            size=self.size,
            weight_inplace_update=self.weight_inplace_update,
        )
        n.patches = {k: v[:] for k, v in self.patches.items()}
        n.patches_uuid = self.patches_uuid
        n.object_patches = self.object_patches.copy()
        n.weight_wrapper_patches = self.weight_wrapper_patches.copy()
        n.model_options = comfy.utils.deepcopy_list_dict(self.model_options)
        n.parent = self
        n.force_cast_weights = self.force_cast_weights
        n.backup, n.backup_buffers, n.object_patches_backup, n.pinned = model_override[1]

        n.attachments = {}
        for k, v in self.attachments.items():
            n.attachments[k] = v.on_model_patcher_clone() if hasattr(v, "on_model_patcher_clone") else v

        for k, c in self.additional_models.items():
            n.additional_models[k] = [x.clone() for x in c]

        for k, c in self.callbacks.items():
            n.callbacks[k] = {k1: c1.copy() for k1, c1 in c.items()}

        for k, w in self.wrappers.items():
            n.wrappers[k] = {k1: w1.copy() for k1, w1 in w.items()}

        n.is_injected = self.is_injected
        n.skip_injection = self.skip_injection
        n.injections = {k: v.copy() for k, v in self.injections.items()}

        n.hook_patches = comfy.model_patcher.create_hook_patches_clone(self.hook_patches)
        n.hook_patches_backup = (
            comfy.model_patcher.create_hook_patches_clone(self.hook_patches_backup)
            if self.hook_patches_backup
            else self.hook_patches_backup
        )
        for group, group_dict in self.cached_hook_patches.items():
            n.cached_hook_patches[group] = dict(group_dict)
        n.hook_backup = self.hook_backup
        n.current_hooks = self.current_hooks.clone() if self.current_hooks else self.current_hooks
        n.forced_hooks = self.forced_hooks.clone() if self.forced_hooks else self.forced_hooks
        n.is_clip = self.is_clip
        n.hook_mode = self.hook_mode
        n.cached_patcher_init = self.cached_patcher_init
        n.is_multigpu_base_clone = self.is_multigpu_base_clone
        n.clone_base_uuid = self.clone_base_uuid

        for callback in self.get_all_callbacks(CallbacksMP.ON_CLONE):
            callback(self, n)
        return n

    def _unload_other_loaded_models(self, lora_bytes: int = 0, bypass_lora_bytes: int = 0) -> None:
        """Make room for this model by unloading others, but only as much as it needs.

        ComfyUI sizes a streaming model by its buffers (model_size()), so its own free_memory()
        before the load frees next to nothing. Free here what activate() will want instead:
        nothing when that is already free (a 128 GB Mac keeps its text encoder and VAE beside
        the model), otherwise orphaned weights first, then the MLX text generator, then
        ComfyUI's least recently needed models until it fits (on a 48 GB Mac running MiniMax
        H3 that is all of them, as before).
        """
        if not self.stream_config.unload_other_models:
            return
        mm = comfy.model_management
        device = self.load_device
        try:
            needed = self.stream_engine.memory_needed_bytes(lora_bytes, bypass_lora_bytes)
        except Exception:
            needed = 1 << 62  # cannot size the model: make all the room there is

        def _fits() -> bool:
            try:
                return mm.get_free_memory(device) >= needed
            except Exception:
                return False

        if _fits():
            return
        if getattr(device, "type", None) == "mps":
            try:
                from .. import mps_orphan_gc
                mps_orphan_gc._collect_if_orphaned(mm)
            except Exception:
                pass
            if _fits():
                return
        try:
            from .. import mlx_textgen
            mlx_textgen.release("streaming model needs the memory")
        except Exception:
            pass
        if _fits():
            return
        # load_models_gpu() loads its batch in reverse order and lists each model as loaded right
        # after loading it, so a ControlNet or other model from the same batch can already be in
        # current_loaded_models here: keep those, or they are unloaded just before sampling.
        incoming: list = []
        try:
            from .. import mps_orphan_gc
            incoming = mps_orphan_gc.incoming_models()
        except Exception:
            pass
        keep = [
            lm
            for lm in mm.current_loaded_models
            if lm.model is not None and (lm.model.is_clone(self) or any(lm.model is p for p in incoming))
        ]
        if len(keep) < len(mm.current_loaded_models):
            mm.free_memory(min(needed, 1 << 60), device, keep_loaded=keep)

    def load(self, device_to=None, lowvram_model_memory=0, force_patch_weights=False, full_load=False):
        if device_to is None:
            device_to = self.load_device

        with self.use_ejected():
            self.unpatch_hooks()
            lora_total, _lora_merged, lora_bypass = estimate_attached_lora_bytes(self)
            self._unload_other_loaded_models(lora_total, lora_bypass)

            self.stream_engine._last_patcher_ref = weakref.ref(self)
            self.stream_engine._ensure_root_guard_hooks()

            working_set = self.stream_engine.activate(
                device=device_to,
                patches=self.patches,
                force_cast_weights=self.force_cast_weights,
                lora_bytes=lora_total,
                bypass_lora_bytes=lora_bypass,
            )

            for n, m in self.model.named_modules():
                if not hasattr(m, "comfy_cast_weights"):
                    continue
                for param_key in ("weight", "bias"):
                    full_key = f"{n}.{param_key}" if n else param_key
                    if full_key in self.weight_wrapper_patches:
                        lst = list(getattr(m, f"{param_key}_function", []))
                        lst.extend(self.weight_wrapper_patches[full_key])
                        setattr(m, f"{param_key}_function", lst)
                comfy.model_patcher.move_weight_functions(m, device_to)

            self.model.device = device_to
            self.model.model_lowvram = False
            self.model.model_loaded_weight_memory = working_set
            self.model.model_offload_buffer_memory = 0
            self.model.lowvram_patch_counter = len(self.patches)
            self.model.current_weight_patches_uuid = self.patches_uuid

            for callback in self.get_all_callbacks(CallbacksMP.ON_LOAD):
                callback(self, device_to, lowvram_model_memory, force_patch_weights, False)

            self.apply_hooks(self.forced_hooks, force_apply=True)

    def patch_model(self, device_to=None, lowvram_model_memory=0, load_weights=True, force_patch_weights=False):
        with self.use_ejected():
            for k, v in self.object_patches.items():
                old = comfy.utils.set_attr(self.model, k, v)
                if k not in self.object_patches_backup:
                    self.object_patches_backup[k] = old
            if load_weights:
                self.load(device_to=device_to, lowvram_model_memory=lowvram_model_memory, force_patch_weights=force_patch_weights)
        self.inject_model()
        return self.model

    def partially_load(self, device_to, extra_memory=0, force_patch_weights=False):
        with self.use_ejected(skip_and_inject_on_exit_only=True):
            needs_reload = (
                self.model.model_loaded_weight_memory == 0
                or self.model.device != device_to
                or self.model.current_weight_patches_uuid != self.patches_uuid
                or force_patch_weights
                or self.stream_engine.needs_generation_rearm
            )
            if not needs_reload:
                self.patch_model(load_weights=False)
                self.apply_hooks(self.forced_hooks, force_apply=True)
                # Blocks demoted since the last run (to fit a text encoder or VAE decode, or by
                # the pressure guard) come back while memory allows, as a native partial load
                # would; otherwise they would stream from SSD on every later step.
                limit = int(extra_memory) if 0 < extra_memory < 1e30 else None
                promoted = self.stream_engine.promote_streamed_groups(max_bytes=limit)
                if promoted:
                    self.model.model_loaded_weight_memory = self.stream_engine.live_working_set_bytes()
                return promoted

            prev_used = self.model.model_loaded_weight_memory
            self.unpatch_model(self.offload_device, unpatch_weights=True)
            self.patch_model(load_weights=False)
            try:
                self.load(device_to=device_to, force_patch_weights=force_patch_weights, full_load=False)
            except Exception:
                self.detach()
                raise
            return max(0, self.model.model_loaded_weight_memory - prev_used)

    def partially_unload(self, device_to, memory_to_free=0, force_patch_weights=False):
        with self.use_ejected():
            freed = self.stream_engine._demote_resident_groups(int(memory_to_free))
            if freed >= memory_to_free:
                self.model.model_loaded_weight_memory = self.stream_engine.live_working_set_bytes()
                return freed
            prev = self.model.model_loaded_weight_memory
            self.unpatch_model(device_to, unpatch_weights=True)
            return max(freed, prev)

    def unpatch_model(self, device_to=None, unpatch_weights=True):
        self.eject_model()
        if unpatch_weights:
            self.unpatch_hooks()
            self.stream_engine.deactivate(release_arena=True)
            for m in self.model.modules():
                comfy.model_patcher.move_weight_functions(m, device_to)
                if hasattr(m, "weight_function"):
                    m.weight_function = []
                if hasattr(m, "bias_function"):
                    m.bias_function = []
            self.model.current_weight_patches_uuid = None
            self.backup.clear()
            self.model.device = device_to if device_to is not None else self.offload_device
            self.model.model_loaded_weight_memory = 0
            self.model.model_offload_buffer_memory = 0
            self.model.lowvram_patch_counter = 0

        for k in list(self.object_patches_backup.keys()):
            comfy.utils.set_attr(self.model, k, self.object_patches_backup[k])
        self.object_patches_backup.clear()

    def patch_weight_to_device(self, key, device_to=None, inplace_update=False, return_weight=False, force_cast=False):
        binding = self._binding_by_key.get(key)
        if binding is not None:
            target = device_to if device_to is not None else self.load_device
            self.stream_engine._plan_binding(binding, target)
            prev_patches = self.stream_engine._patches
            self.stream_engine._patches = self.patches
            try:
                tensor = self.stream_engine._materialize_binding_standalone(binding, target)
            finally:
                self.stream_engine._patches = prev_patches
            if return_weight:
                return tensor
            binding.bind_tensor(tensor)
            return tensor
        return super().patch_weight_to_device(
            key,
            device_to=device_to,
            inplace_update=inplace_update,
            return_weight=return_weight,
            force_cast=force_cast,
        )

    def cleanup(self):
        self.stream_engine.cleanup_after_run()
        super().cleanup()

    def detach(self, unpatch_all=True):
        self.stream_engine.cleanup_after_run()
        return super().detach(unpatch_all=unpatch_all)
