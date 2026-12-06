"""RAM + (model + LoRA) size-aware streaming thresholds and Unified Memory budgeting.

Determines:
  1. Whether auto-streaming is eligible on this Mac (default: every Apple Silicon Mac; an
     optional RAM ceiling can limit it to smaller Macs).
  2. Size thresholds for header-indexing and streaming based on total RAM and (model + LoRA) size:
       - On 48 GB Macs, huge models like MiniMax H3 (~21 GB DiT + 0.6 GB LoRA; 15.7 GB Qwen3-VL-32B)
         and LTX 2.5 (~21.5 GB DiT; 15.4 GB Gemma4-12B) stream automatically, while mid-size models
         like Krea 2 (12.9 GB + LoRAs) stay on the native resident path.
       - On smaller Macs (8/16/24/32/36 GB), thresholds scale down proportionally with RAM, and
         borderline models that cross the threshold once LoRAs are attached switch to streaming.
       - On larger Macs (64-512 GB) they scale up the same way, so only a model that is large
         for that Mac (about 30% of its RAM or more) leaves ComfyUI's standard loader. It then
         stays fully resident whenever it fits, and streams only the part that does not.
  3. How much Unified RAM to use for pinned resident blocks vs leave free for macOS, activations,
     and attached LoRAs — separating the pinning-time reserve (before activations & bypass LoRAs
     allocate) from the live runtime OS-headroom floor enforced during forward passes.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

_GIB = 1024 ** 3
_MIB = 1024 ** 2

# Default RAM ceiling for automatic streaming: none. The thresholds below scale with RAM, so a
# big Mac only indexes models that are big for it. AS_STREAM_MAX_RAM_GB sets a ceiling.
DEFAULT_MAX_AUTO_RAM_GB: float | None = None

# Fraction of total RAM above which (model + LoRA) should stream instead of pinning everything.
# On 48 GB: diffusion = 18.2 GB (Krea 2 12.9 GB stays native; H3 21.0+0.6 GB & LTX 2.5 21.5 GB stream).
#           CLIP      = 14.4 GB (Qwen3-VL-4B 4.8 GB stays native; Qwen3-VL-32B 15.7 GB & Gemma4-12B 15.4 GB stream).
_DIFFUSION_THRESHOLD_FRAC = 0.38
_CLIP_THRESHOLD_FRAC = 0.30
_INDEX_MARGIN_FRAC = 0.80  # Header-index models within 20% of threshold so attached LoRAs can trigger streaming.


@dataclass(frozen=True, slots=True)
class AutoThresholds:
    """Hardware-derived streaming eligibility and thresholds."""

    auto_active: bool
    diffusion_stream_gb: float
    diffusion_index_gb: float
    clip_stream_gb: float


@dataclass(frozen=True, slots=True)
class MemoryBudgetPlan:
    """Resolved RAM usage and free-headroom plan for a specific (model, LoRA, RAM) combination."""

    should_stream: bool
    max_resident_bytes: int
    runtime_min_free_bytes: int    # Live OS floor enforced during forward passes (after activations & LoRAs exist)
    pin_free_reserve_bytes: int    # Reserve kept free at activate() time (os + activation + lora)
    os_reserve_bytes: int
    activation_reserve_bytes: int
    lora_reserve_bytes: int
    mps_trim_ceiling_bytes: int
    mps_evict_ceiling_bytes: int
    stream_threshold_bytes: int
    model_plus_lora_bytes: int
    recommended_slots: int


def compute_auto_thresholds(
    total_ram_gb: float,
    max_auto_ram_gb: float | None = DEFAULT_MAX_AUTO_RAM_GB,
    force_enable: bool | None = None,
) -> AutoThresholds:
    """Compute default auto-streaming eligibility and GB thresholds from total system RAM.

    ``max_auto_ram_gb`` (``None`` or <= 0: no ceiling) limits auto-streaming to Macs with at
    most that much RAM. ``force_enable=True`` overrides the ceiling (e.g. ``AS_STREAM_ENABLE=1``);
    ``force_enable=False`` disables auto-streaming unconditionally.
    """
    ram = max(1.0, float(total_ram_gb))
    if force_enable is not None:
        auto_active = bool(force_enable)
    elif max_auto_ram_gb is None or float(max_auto_ram_gb) <= 0:
        auto_active = True
    else:
        auto_active = ram <= float(max_auto_ram_gb)

    diff_stream = max(6.0, round(ram * _DIFFUSION_THRESHOLD_FRAC, 1))
    diff_index = max(4.5, round(diff_stream * _INDEX_MARGIN_FRAC, 1))
    clip_stream = max(4.8, round(ram * _CLIP_THRESHOLD_FRAC, 1))

    return AutoThresholds(
        auto_active=auto_active,
        diffusion_stream_gb=diff_stream,
        diffusion_index_gb=diff_index,
        clip_stream_gb=clip_stream,
    )


def _tensor_nbytes(t: object, seen_ptrs: set[tuple[int, int]]) -> int:
    if not torch.is_tensor(t) or t.is_meta:
        return 0
    try:
        key = (t.untyped_storage().data_ptr(), int(t.nbytes))
    except Exception:
        key = (id(t), int(getattr(t, "nbytes", 0)))
    if key in seen_ptrs:
        return 0
    seen_ptrs.add(key)
    return int(t.nbytes)


def _walk_tensors_nbytes(obj: object, seen_objs: set[int], seen_ptrs: set[tuple[int, int]], depth: int = 0) -> int:
    """Recursively measure unique non-meta tensor bytes inside patches, adapters, or injection closures."""
    if obj is None or depth > 12:
        return 0
    if torch.is_tensor(obj):
        return _tensor_nbytes(obj, seen_ptrs)

    oid = id(obj)
    if oid in seen_objs:
        return 0
    seen_objs.add(oid)

    total = 0
    if isinstance(obj, (list, tuple, set)):
        for item in obj:
            total += _walk_tensors_nbytes(item, seen_objs, seen_ptrs, depth + 1)
        return total

    if isinstance(obj, dict):
        for v in obj.values():
            total += _walk_tensors_nbytes(v, seen_objs, seen_ptrs, depth + 1)
        return total

    # WeightAdapterBase / LoRAAdapter / BypassForwardHook / BypassInjectionManager / PatcherInjection
    weights = getattr(obj, "weights", None)
    if weights is not None:
        total += _walk_tensors_nbytes(weights, seen_objs, seen_ptrs, depth + 1)

    for attr in ("adapters", "hooks", "adapter", "inject", "eject", "__closure__"):
        sub = getattr(obj, attr, None)
        if sub is None:
            continue
        if attr == "__closure__":
            for cell in sub:
                try:
                    val = cell.cell_contents
                except ValueError:
                    continue
                # Skip back-references to nn.Module / ModelPatcher so we only count LoRA weights.
                if isinstance(val, torch.nn.Module) or hasattr(val, "stream_engine"):
                    continue
                total += _walk_tensors_nbytes(val, seen_objs, seen_ptrs, depth + 1)
        elif not isinstance(sub, torch.nn.Module):
            total += _walk_tensors_nbytes(sub, seen_objs, seen_ptrs, depth + 1)

    return total


def estimate_attached_lora_bytes(patcher: object) -> tuple[int, int, int]:
    """Return ``(total_lora_bytes, merged_patch_bytes, bypass_lora_bytes)`` attached to *patcher*.

    Counts:
      - ``patcher.patches`` (standard LoraLoader / rgthree Power Lora Loader patches)
      - ``patcher.weight_wrapper_patches`` and ``patcher.hook_patches``
      - ``patcher.injections`` (Bypass LoRAs, including stacked Load LoRA (Bypass, Optional) slots)
    """
    seen_ptrs: set[tuple[int, int]] = set()
    seen_objs: set[int] = set()

    merged_bytes = 0
    patches = getattr(patcher, "patches", None)
    if isinstance(patches, dict) and patches:
        merged_bytes += _walk_tensors_nbytes(patches, seen_objs, seen_ptrs)

    wwp = getattr(patcher, "weight_wrapper_patches", None)
    if isinstance(wwp, dict) and wwp:
        merged_bytes += _walk_tensors_nbytes(wwp, seen_objs, seen_ptrs)

    hp = getattr(patcher, "hook_patches", None)
    if isinstance(hp, dict) and hp:
        merged_bytes += _walk_tensors_nbytes(hp, seen_objs, seen_ptrs)

    bypass_bytes = 0
    injections = getattr(patcher, "injections", None)
    if isinstance(injections, dict) and injections:
        bypass_bytes += _walk_tensors_nbytes(injections, seen_objs, seen_ptrs)

    return merged_bytes + bypass_bytes, merged_bytes, bypass_bytes


def compute_reserves(
    *,
    model_bytes: int,
    lora_bytes: int,
    bypass_lora_bytes: int,
    total_ram_bytes: int,
    role: str = "diffusion",
    min_free_override_gb: float | None = None,
) -> tuple[int, int, int, int]:
    """Return ``(os_reserve, activation_reserve, lora_reserve, pin_free_reserve)`` in bytes.

    The RAM a model leaves free when it pins its weights: the OS floor, room for activations,
    and room for its LoRAs. ``plan_memory_budget`` and the streaming patcher's unload of other
    models both use it, so the two agree on what "the model fits" means.
    """
    R = max(int(total_ram_bytes), 4 * _GIB)
    model_b = max(0, int(model_bytes))
    lora_b = max(0, int(lora_bytes))
    bypass_b = max(0, min(lora_b, int(bypass_lora_bytes)))
    merged_b = max(0, lora_b - bypass_b)

    # OS baseline reserve (runtime free-RAM floor once activations + LoRAs are live).
    if min_free_override_gb is not None and min_free_override_gb > 0:
        os_reserve = int(min_free_override_gb * _GIB)
    else:
        os_reserve = int(min(6.0 * _GIB, max(2.0 * _GIB, 0.10 * R)))

    # Activation / KV-cache / Metal scratch reserve scaled by model size and system RAM.
    if role == "clip":
        act_reserve = int(min(0.10 * R, max(1.0 * _GIB, 0.10 * model_b)))
    else:
        act_reserve = int(min(0.16 * R, max(1.5 * _GIB, 0.18 * model_b)))

    # LoRA footprint reserve (bypass adapters stay resident on MPS; merged LoRAs need transient workspace).
    lora_reserve = int(bypass_b * 1.15) + min(merged_b, 512 * _MIB)

    # Cap total pre-activation reserve so we never starve the streaming engine on small Macs.
    pin_free_reserve = min(os_reserve + act_reserve + lora_reserve, int(R * 0.45))
    pin_free_reserve = max(pin_free_reserve, os_reserve)
    return os_reserve, act_reserve, lora_reserve, pin_free_reserve


def plan_memory_budget(
    *,
    model_bytes: int,
    lora_bytes: int,
    bypass_lora_bytes: int,
    total_ram_bytes: int,
    available_ram_bytes: int,
    mps_recommended_max: int,
    mps_driver_bytes: int,
    mps_allocator_limit: int | None,
    arena_bytes: int,
    role: str = "diffusion",
    requested_resident_gb: float = -1.0,
    min_free_override_gb: float | None = None,
    stream_threshold_gb: float | None = None,
    mps_slots_override: int | None = None,
) -> MemoryBudgetPlan:
    """Compute how much RAM to use for resident blocks and how much to leave free.

    All defaults scale smoothly from ``(model_bytes, lora_bytes, total_ram_bytes, role)``:
      - ``os_reserve``: ``clamp(0.10 * R, 2.0 GiB, 6.0 GiB)`` — live OS headroom floor.
      - ``activation_reserve``: ``clamp(0.18 * model, 1.5 GiB, 0.16 * R)`` for diffusion
        (``clamp(0.10 * model, 1.0 GiB, 0.10 * R)`` for CLIP).
      - ``lora_reserve``: ``1.15 * bypass_lora_bytes + min(merged_lora_bytes, 512 MiB)`` —
        reserves MPS memory for bypass LoRA adapters (injected after ``load()``) plus
        transient merge workspace.
      - ``pin_free_reserve``: ``os_reserve + activation_reserve + lora_reserve`` (capped
        below ``0.45 * R`` so small Macs still retain positive headroom for weights/arena).
    """
    R = max(int(total_ram_bytes), 4 * _GIB)
    total_ram_gb = R / _GIB
    model_b = max(0, int(model_bytes))
    lora_b = max(0, int(lora_bytes))
    bypass_b = max(0, min(lora_b, int(bypass_lora_bytes)))

    # 1-3. OS floor, activation and LoRA reserves (see compute_reserves).
    os_reserve, act_reserve, lora_reserve, pin_free_reserve = compute_reserves(
        model_bytes=model_b,
        lora_bytes=lora_b,
        bypass_lora_bytes=bypass_b,
        total_ram_bytes=R,
        role=role,
        min_free_override_gb=min_free_override_gb,
    )

    # 4. Metal working-set / MPS allocator ceilings (harmonized with prestartup_script watermark).
    rec_max = int(mps_recommended_max) if mps_recommended_max > 0 else int(R * 0.75)
    trim_from_rec = int(rec_max * 0.90)
    evict_from_rec = int(rec_max * 0.95)
    if mps_allocator_limit is not None and mps_allocator_limit > 0:
        mps_trim_ceiling = min(trim_from_rec, int(mps_allocator_limit * 0.88))
        mps_evict_ceiling = min(evict_from_rec, int(mps_allocator_limit * 0.94))
    else:
        mps_trim_ceiling = trim_from_rec
        mps_evict_ceiling = evict_from_rec

    # 5. Threshold for streaming vs staying 100% resident based on (model + LoRA) size vs RAM.
    if stream_threshold_gb is not None:
        threshold_bytes = max(0, int(stream_threshold_gb * _GIB))
    else:
        th = compute_auto_thresholds(total_ram_gb)
        threshold_bytes = int((th.clip_stream_gb if role == "clip" else th.diffusion_stream_gb) * _GIB)

    model_plus_lora = model_b + lora_b

    # 6. Compute safe resident weight budgets (without arena vs with arena).
    #    Inside Metal's working set, reserve activation + bypass LoRA headroom so sampling
    #    and post-load inject_model() do not push driver_allocated past mps_trim_ceiling.
    mps_runtime_reserve = act_reserve + int(bypass_b * 1.15)

    def _safe_budget(reserve_arena: int) -> int:
        ram_room = max(0, int(available_ram_bytes) - pin_free_reserve - reserve_arena)
        mps_room = max(0, mps_trim_ceiling - int(mps_driver_bytes) - mps_runtime_reserve - reserve_arena)
        return min(ram_room, mps_room)

    budget_no_arena = _safe_budget(0)
    budget_with_arena = _safe_budget(max(0, int(arena_bytes)))

    # 7. Decide slots (1 slot on <= 16.5 GB or when a 2-slot arena would squeeze tight memory).
    if mps_slots_override is not None:
        rec_slots = max(1, min(2, int(mps_slots_override)))
    elif total_ram_gb <= 16.5:
        rec_slots = 1
    else:
        rec_slots = 2

    # 8. Resolve whether to stream and exact resident cap.
    if requested_resident_gb == 0.0:
        return MemoryBudgetPlan(
            should_stream=True,
            max_resident_bytes=0,
            runtime_min_free_bytes=os_reserve,
            pin_free_reserve_bytes=pin_free_reserve,
            os_reserve_bytes=os_reserve,
            activation_reserve_bytes=act_reserve,
            lora_reserve_bytes=lora_reserve,
            mps_trim_ceiling_bytes=mps_trim_ceiling,
            mps_evict_ceiling_bytes=mps_evict_ceiling,
            stream_threshold_bytes=threshold_bytes,
            model_plus_lora_bytes=model_plus_lora,
            recommended_slots=rec_slots,
        )

    if requested_resident_gb > 0.0:
        cap = int(requested_resident_gb * _GIB)
        fits_all_no_arena = model_b > 0 and model_b <= min(cap, budget_no_arena)
        if fits_all_no_arena and model_plus_lora < threshold_bytes:
            return MemoryBudgetPlan(
                should_stream=False,
                max_resident_bytes=min(cap, budget_no_arena),
                runtime_min_free_bytes=os_reserve,
                pin_free_reserve_bytes=pin_free_reserve,
                os_reserve_bytes=os_reserve,
                activation_reserve_bytes=act_reserve,
                lora_reserve_bytes=lora_reserve,
                mps_trim_ceiling_bytes=mps_trim_ceiling,
                mps_evict_ceiling_bytes=mps_evict_ceiling,
                stream_threshold_bytes=threshold_bytes,
                model_plus_lora_bytes=model_plus_lora,
                recommended_slots=rec_slots,
            )
        fits_all = model_b > 0 and model_b <= min(cap, budget_no_arena)
        return MemoryBudgetPlan(
            should_stream=not fits_all,
            max_resident_bytes=min(cap, budget_no_arena if fits_all else budget_with_arena),
            runtime_min_free_bytes=os_reserve,
            pin_free_reserve_bytes=pin_free_reserve,
            os_reserve_bytes=os_reserve,
            activation_reserve_bytes=act_reserve,
            lora_reserve_bytes=lora_reserve,
            mps_trim_ceiling_bytes=mps_trim_ceiling,
            mps_evict_ceiling_bytes=mps_evict_ceiling,
            stream_threshold_bytes=threshold_bytes,
            model_plus_lora_bytes=model_plus_lora,
            recommended_slots=rec_slots,
        )

    # Auto mode (requested_resident_gb < 0):
    # If the entire model fits comfortably inside budget_no_arena (leaving os + activation + lora
    # reserves untouched), pin 100% resident with 0 arena bytes (zero SSD I/O, while MemoryPressureGuard
    # remains armed to demote trailing blocks if activations spike unexpectedly).
    if model_b > 0 and model_b <= budget_no_arena:
        return MemoryBudgetPlan(
            should_stream=False,
            max_resident_bytes=budget_no_arena,
            runtime_min_free_bytes=os_reserve,
            pin_free_reserve_bytes=pin_free_reserve,
            os_reserve_bytes=os_reserve,
            activation_reserve_bytes=act_reserve,
            lora_reserve_bytes=lora_reserve,
            mps_trim_ceiling_bytes=mps_trim_ceiling,
            mps_evict_ceiling_bytes=mps_evict_ceiling,
            stream_threshold_bytes=threshold_bytes,
            model_plus_lora_bytes=model_plus_lora,
            recommended_slots=rec_slots,
        )

    # Otherwise stream the overflow: pin what safely fits above pin_free_reserve + arena_bytes.
    return MemoryBudgetPlan(
        should_stream=True,
        max_resident_bytes=budget_with_arena,
        runtime_min_free_bytes=os_reserve,
        pin_free_reserve_bytes=pin_free_reserve,
        os_reserve_bytes=os_reserve,
        activation_reserve_bytes=act_reserve,
        lora_reserve_bytes=lora_reserve,
        mps_trim_ceiling_bytes=mps_trim_ceiling,
        mps_evict_ceiling_bytes=mps_evict_ceiling,
        stream_threshold_bytes=threshold_bytes,
        model_plus_lora_bytes=model_plus_lora,
        recommended_slots=rec_slots,
    )
