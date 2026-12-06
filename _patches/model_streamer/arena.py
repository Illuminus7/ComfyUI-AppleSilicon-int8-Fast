"""Fixed-size ping-pong staging arena and Apple Silicon memory pressure guard.

Prevents PyTorch MPS allocator fragmentation and macOS swap thrashing by reusing
a small, statically-sized set of flat uint8 byte arenas across all streamed blocks
and trimming idle Metal caches when unified memory headroom narrows.
"""

from __future__ import annotations

import logging
import threading

import psutil
import torch

logger = logging.getLogger("AppleSiliconStreamer")

BUFFER_ALIGNMENT = 256  # Metal constant/buffer alignment on Apple Silicon

_DTYPE_SUPPORT_CACHE: dict[tuple[str, torch.dtype], bool] = {}
_DTYPE_CACHE_LOCK = threading.Lock()

_ALWAYS_MPS_DTYPES = frozenset({
    torch.float32,
    torch.float16,
    torch.bfloat16,
    torch.int8,
    torch.uint8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.bool,
})


def align_up(nbytes: int, alignment: int = BUFFER_ALIGNMENT) -> int:
    if nbytes <= 0:
        return 0
    return (nbytes + alignment - 1) // alignment * alignment


def device_supports_dtype(device: torch.device, dtype: torch.dtype) -> bool:
    """Return True if *device* natively supports storing and casting *dtype*."""
    if device.type != "mps":
        return True
    if dtype in _ALWAYS_MPS_DTYPES:
        return True

    key = (device.type, dtype)
    cached = _DTYPE_SUPPORT_CACHE.get(key)
    if cached is not None:
        return cached

    with _DTYPE_CACHE_LOCK:
        cached = _DTYPE_SUPPORT_CACHE.get(key)
        if cached is not None:
            return cached
        supported = False
        try:
            probe = torch.empty((1,), dtype=dtype, device=device)
            _ = probe.to(torch.bfloat16)
            supported = True
        except Exception:
            supported = False
        _DTYPE_SUPPORT_CACHE[key] = supported
        return supported


def synchronize_device(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def empty_device_cache(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


class _SlotFence:
    """Synchronizes completion of GPU kernels reading an arena slot before reuse."""

    def __init__(self, device: torch.device):
        self.device = device
        self._event = None
        self._pending = False
        if device.type == "mps" and hasattr(torch.mps, "Event"):
            try:
                self._event = torch.mps.Event(enable_timing=False)
            except Exception:
                self._event = None
        elif device.type == "cuda":
            self._event = torch.cuda.Event(enable_timing=False)

    def record(self) -> None:
        if self.device.type == "cpu":
            return
        if self._event is not None:
            self._event.record()
        self._pending = True

    def wait(self) -> None:
        if not self._pending:
            return
        if self._event is not None:
            self._event.synchronize()
        else:
            synchronize_device(self.device)
        self._pending = False


class PingPongArena:
    """Reusable flat uint8 staging buffers for zero-churn SSD-to-MPS streaming.

    Layout on MPS:
      - 1 CPU raw read buffer (filled by background pread while GPU runs current block)
      - 1 optional CPU staged buffer (only allocated if CPU cast/dequant is needed)
      - 1 or 2 MPS device buffers (ping-pong ring fenced by MPS Events)

    Layout on CPU:
      - 1 or 2 CPU buffers (background thread reads into idle slot while main runs active slot)
    """

    def __init__(self, device: torch.device, num_device_slots: int = 2):
        self.device = device
        self.num_device_slots = max(1, min(2, int(num_device_slots)))
        self.cpu_raw: torch.Tensor | None = None
        self.cpu_staged: torch.Tensor | None = None
        self.device_slots: list[torch.Tensor] = []
        self._fences: list[_SlotFence] = []
        self._next_slot = 0

        self._cpu_alt_raw: list[torch.Tensor] = []
        self._cpu_alt_staged: list[torch.Tensor] = []
        self._cpu_raw_capacity = 0
        self._cpu_staged_capacity = 0
        self._device_capacity = 0

    def allocated_bytes(self) -> int:
        total = 0
        if self.cpu_raw is not None:
            total += self.cpu_raw.numel()
        if self.cpu_staged is not None:
            total += self.cpu_staged.numel()
        for buf in self.device_slots:
            total += buf.numel()
        for buf in self._cpu_alt_raw:
            total += buf.numel()
        for buf in self._cpu_alt_staged:
            total += buf.numel()
        return total

    def ensure_cpu_raw(self, required_bytes: int, slot: int = 0) -> torch.Tensor:
        aligned = align_up(required_bytes)
        if self.device.type == "cpu":
            if aligned > self._cpu_raw_capacity or len(self._cpu_alt_raw) < self.num_device_slots:
                new_cap = max(aligned, self._cpu_raw_capacity)
                self._cpu_alt_raw = [
                    torch.empty((new_cap,), dtype=torch.uint8, device="cpu")
                    for _ in range(self.num_device_slots)
                ]
                self._cpu_raw_capacity = new_cap
            return self._cpu_alt_raw[slot % self.num_device_slots]

        if self.cpu_raw is None or self.cpu_raw.numel() < aligned:
            self.cpu_raw = torch.empty((aligned,), dtype=torch.uint8, device="cpu")
            self._cpu_raw_capacity = aligned
        return self.cpu_raw

    def ensure_cpu_staged(self, required_bytes: int, slot: int = 0) -> torch.Tensor:
        aligned = align_up(required_bytes)
        if self.device.type == "cpu":
            if aligned > self._cpu_staged_capacity or len(self._cpu_alt_staged) < self.num_device_slots:
                new_cap = max(aligned, self._cpu_staged_capacity)
                self._cpu_alt_staged = [
                    torch.empty((new_cap,), dtype=torch.uint8, device="cpu")
                    for _ in range(self.num_device_slots)
                ]
                self._cpu_staged_capacity = new_cap
            return self._cpu_alt_staged[slot % self.num_device_slots]

        if self.cpu_staged is None or self.cpu_staged.numel() < aligned:
            self.cpu_staged = torch.empty((aligned,), dtype=torch.uint8, device="cpu")
            self._cpu_staged_capacity = aligned
        return self.cpu_staged

    def ensure_device_slots(self, required_bytes: int) -> None:
        if self.device.type == "cpu" or required_bytes <= 0:
            return
        aligned = align_up(required_bytes)
        if len(self.device_slots) == self.num_device_slots and self._device_capacity >= aligned:
            return

        if self.device_slots:
            for fence in self._fences:
                fence.wait()
            self.device_slots.clear()
            self._fences.clear()
            empty_device_cache(self.device)

        self.device_slots = [
            torch.empty((aligned,), dtype=torch.uint8, device=self.device)
            for _ in range(self.num_device_slots)
        ]
        self._fences = [_SlotFence(self.device) for _ in range(self.num_device_slots)]
        self._device_capacity = aligned
        self._next_slot = 0

    def acquire_device_slot(self, required_bytes: int) -> tuple[int, torch.Tensor | None]:
        if self.device.type == "cpu":
            slot = self._next_slot
            self._next_slot = (slot + 1) % self.num_device_slots
            return slot, None

        self.ensure_device_slots(required_bytes)
        slot = self._next_slot
        self._next_slot = (slot + 1) % self.num_device_slots
        self._fences[slot].wait()
        return slot, self.device_slots[slot]

    def mark_slot_done(self, slot: int) -> None:
        if 0 <= slot < len(self._fences):
            self._fences[slot].record()

    def wait_all(self) -> None:
        for fence in self._fences:
            fence.wait()

    def release(self) -> None:
        self.wait_all()
        had_device = bool(self.device_slots)
        self.cpu_raw = None
        self.cpu_staged = None
        self.device_slots.clear()
        self._fences.clear()
        self._cpu_alt_raw.clear()
        self._cpu_alt_staged.clear()
        self._cpu_raw_capacity = 0
        self._cpu_staged_capacity = 0
        self._device_capacity = 0
        self._next_slot = 0
        if had_device:
            empty_device_cache(self.device)


def _query_mps_allocator_limit() -> int | None:
    try:
        from .. import mps_free_memory
        return mps_free_memory._allocator_limit()
    except Exception:
        return None


def _query_swap_used() -> int:
    try:
        return int(psutil.swap_memory().used)
    except Exception:
        return 0


class MemoryPressureGuard:
    """Monitors Apple Silicon unified memory, Metal driver footprint, and swap growth.

    Separates:
      - ``pin_free_reserve_bytes`` (used during ``activate()`` before activations and bypass
        LoRAs allocate, reserving room for OS + activations + LoRAs)
      - ``min_free_ram_bytes`` (the live OS headroom floor enforced in ``check_and_trim()``
        during forward passes, when activations and LoRAs are already allocated)
      - ``swap_trigger_bytes`` (if macOS starts paging out during pinning or forward passes
        and swap grows by >= this delta above the watermark, trim MPS cache and demote
        resident blocks back to SSD before swap snowballs).
    """

    def __init__(
        self,
        device: torch.device,
        min_free_ram_gb: float = 3.0,
        mps_trim_ratio: float = 0.88,
        mps_evict_ratio: float = 0.94,
        *,
        pin_free_reserve_bytes: int | None = None,
        mps_pin_reserve_bytes: int = 0,
        mps_trim_ceiling_bytes: int | None = None,
        mps_evict_ceiling_bytes: int | None = None,
        swap_trigger_bytes: int = 256 * 1024 * 1024,
    ):
        self.device = device
        self.min_free_ram_bytes = max(0, int(min_free_ram_gb * (1024 ** 3)))
        self.pin_free_reserve_bytes = (
            max(self.min_free_ram_bytes, int(pin_free_reserve_bytes))
            if pin_free_reserve_bytes is not None
            else self.min_free_ram_bytes
        )
        self.mps_pin_reserve_bytes = max(0, int(mps_pin_reserve_bytes))
        self.mps_trim_ratio = mps_trim_ratio
        self.mps_evict_ratio = mps_evict_ratio
        self.swap_trigger_bytes = max(0, int(swap_trigger_bytes))
        self._swap_watermark = _query_swap_used()
        self._mps_recommended_max = self._query_mps_recommended_max()
        self._mps_allocator_limit = _query_mps_allocator_limit() if device.type == "mps" else None

        if mps_trim_ceiling_bytes is not None and mps_trim_ceiling_bytes > 0:
            self._mps_trim_ceiling = int(mps_trim_ceiling_bytes)
        elif self._mps_recommended_max > 0:
            c = int(self._mps_recommended_max * self.mps_trim_ratio)
            if self._mps_allocator_limit:
                c = min(c, int(self._mps_allocator_limit * self.mps_trim_ratio))
            self._mps_trim_ceiling = c
        else:
            self._mps_trim_ceiling = 0

        if mps_evict_ceiling_bytes is not None and mps_evict_ceiling_bytes > 0:
            self._mps_evict_ceiling = int(mps_evict_ceiling_bytes)
        elif self._mps_recommended_max > 0:
            c = int(self._mps_recommended_max * self.mps_evict_ratio)
            if self._mps_allocator_limit:
                c = min(c, int(self._mps_allocator_limit * self.mps_evict_ratio))
            self._mps_evict_ceiling = c
        else:
            self._mps_evict_ceiling = 0

    def reset_swap_baseline(self) -> int:
        """Record current swap_used as the baseline watermark for active forward passes."""
        self._swap_watermark = _query_swap_used()
        return self._swap_watermark

    def _swap_growth(self, available_bytes: int, consume: bool = True) -> int:
        """Swap growth above the watermark that counts as our own memory pressure, else 0.

        macOS swap rarely shrinks and grows on its own (idle apps paged out, the compressor
        spilling), so growth alone says little. It counts only while free RAM is below the
        pinning reserve; growth seen with RAM to spare just moves the watermark up, so later
        real pressure is measured from there and not from a stale low mark. ``consume=False``
        reports counted growth without moving the watermark (pinning checks), so the next
        check_and_trim() still acts on it.
        """
        if self.swap_trigger_bytes <= 0:
            return 0
        swap_used = _query_swap_used()
        if swap_used < self._swap_watermark:
            self._swap_watermark = swap_used
            return 0
        delta = swap_used - self._swap_watermark
        if delta < self.swap_trigger_bytes:
            return 0
        tight = available_bytes < self.pin_free_reserve_bytes
        if consume or not tight:
            self._swap_watermark = swap_used
        return delta if tight else 0

    def _query_mps_recommended_max(self) -> int:
        if self.device.type != "mps":
            return 0
        fn = getattr(torch.mps, "recommended_max_memory", None)
        if callable(fn):
            try:
                return int(fn())
            except Exception:
                pass
        return int(psutil.virtual_memory().total * 0.75)

    def mps_memory_stats(self) -> tuple[int, int, int]:
        """Return (current_allocated, driver_allocated, recommended_max) in bytes."""
        if self.device.type != "mps":
            return 0, 0, 0
        current = int(torch.mps.current_allocated_memory()) if hasattr(torch.mps, "current_allocated_memory") else 0
        driver = int(torch.mps.driver_allocated_memory()) if hasattr(torch.mps, "driver_allocated_memory") else current
        return current, driver, self._mps_recommended_max

    def safe_resident_budget_bytes(self, requested_gb: float, arena_reserve_bytes: int) -> int:
        """Compute safe resident cache size in bytes at activation/pinning time."""
        if requested_gb == 0:
            return 0
        vm = psutil.virtual_memory()
        if self._swap_growth(vm.available, consume=False) > 0:
            return 0
        headroom = max(self.pin_free_reserve_bytes, 1 * 1024 ** 3)
        available_for_weights = max(0, vm.available - headroom - arena_reserve_bytes)

        if self.device.type == "mps" and self._mps_trim_ceiling > 0:
            _, driver, _ = self.mps_memory_stats()
            mps_headroom = max(0, self._mps_trim_ceiling - driver - self.mps_pin_reserve_bytes - arena_reserve_bytes)
            available_for_weights = min(available_for_weights, mps_headroom)

        if requested_gb < 0:
            return available_for_weights
        requested = int(requested_gb * (1024 ** 3))
        return min(requested, available_for_weights)

    def check_and_trim(self) -> int:
        """Trim idle Metal allocator buffers if pressure is high; return bytes to evict from resident cache."""
        ram_or_mps_evict = 0
        swap_evict = 0
        need_trim = False
        driver_before = 0

        if self.device.type == "mps" and self._mps_trim_ceiling > 0:
            current, driver_before, _ = self.mps_memory_stats()
            idle_cached = max(0, driver_before - current)
            if driver_before > self._mps_trim_ceiling and idle_cached > 256 * 1024 * 1024:
                need_trim = True
            if driver_before > self._mps_evict_ceiling:
                need_trim = True
                ram_or_mps_evict = max(ram_or_mps_evict, driver_before - self._mps_trim_ceiling)

        avail = psutil.virtual_memory().available
        if self.min_free_ram_bytes > 0 and avail < self.min_free_ram_bytes:
            need_trim = True
            ram_or_mps_evict = max(ram_or_mps_evict, self.min_free_ram_bytes - avail)

        swap_delta = self._swap_growth(avail)
        if swap_delta > 0:
            need_trim = True
            swap_evict = max(swap_delta * 2, 1 << 30)
            logger.info(
                "[AppleSilicon-int8-Fast/streamer] Swap grew by +%.2f GB with %.2f GB RAM free; "
                "trimming MPS cache and requesting %.2f GB resident demotion.",
                swap_delta / (1024 ** 3),
                avail / (1024 ** 3),
                swap_evict / (1024 ** 3),
            )

        if need_trim:
            empty_device_cache(self.device)
            driver_freed = 0
            if self.device.type == "mps":
                _, driver_after, _ = self.mps_memory_stats()
                driver_freed = max(0, driver_before - driver_after)
                if ram_or_mps_evict > 0 and self._mps_evict_ceiling > 0:
                    if driver_after <= self._mps_evict_ceiling:
                        avail_after = psutil.virtual_memory().available
                        if avail_after >= self.min_free_ram_bytes:
                            ram_or_mps_evict = 0
            if swap_evict > 0 and driver_freed > 0:
                swap_evict = max(0, swap_evict - driver_freed)

        return max(ram_or_mps_evict, swap_evict)
