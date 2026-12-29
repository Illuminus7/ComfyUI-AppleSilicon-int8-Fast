"""Direct SSD I/O and header-only safetensors indexing for Apple Silicon.

Reads safetensors headers without mmap'ing multi-gigabyte model files and streams
tensor bytes directly into pre-allocated buffers using POSIX pread(2) with
macOS F_NOCACHE to bypass the Unified Buffer Cache and prevent swap pressure.
"""

from __future__ import annotations

import ctypes
import errno
import json
import logging
import math
import os
import struct
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass

import torch

try:
    import fcntl
except ImportError:
    fcntl = None

logger = logging.getLogger("AppleSiliconStreamer")

_IS_DARWIN = sys.platform == "darwin"
_IS_LINUX = sys.platform.startswith("linux")

# macOS <sys/fcntl.h> constants
_F_RDAHEAD = getattr(fcntl, "F_RDAHEAD", 45) if fcntl is not None else 45
_F_NOCACHE = getattr(fcntl, "F_NOCACHE", 48) if fcntl is not None else 48
_POSIX_FADV_DONTNEED = 4

_SAFETENSORS_MAX_HEADER_SIZE = 100_000_000
_MAX_SINGLE_PREAD = 128 * 1024 * 1024  # 128 MiB per syscall (well below INT_MAX)

_SAFETENSORS_DTYPES: dict[str, torch.dtype] = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
    "C64": torch.complex64,
    "U64": torch.uint64,
    "U32": torch.uint32,
    "U16": torch.uint16,
}

for _st_dtype_name, _torch_dtype_attr in (
    ("F8_E4M3", "float8_e4m3fn"),
    ("F8_E5M2", "float8_e5m2"),
    ("F8_E8M0", "float8_e8m0fnu"),
):
    _dt = getattr(torch, _torch_dtype_attr, None)
    if _dt is not None:
        _SAFETENSORS_DTYPES[_st_dtype_name] = _dt

# Metadata, quantization config, and small scalar/tokenizer keys that ComfyUI
# inspects on CPU during model detection or quantization setup.
_ALWAYS_PRELOAD_EXACT = frozenset({
    "scaled_fp8",
    "spiece_model",
    "tekken_model",
    "tokenizer_json",
    "adaln_t_table",
    "edm_mean",
    "edm_std",
    "v_pred",
    "ztsnr",
})

_ALWAYS_PRELOAD_SUFFIXES = (
    ".comfy_quant",
    ".scaled_fp8",
    ".scale_weight",
    ".scale_input",
    ".weight_scale_2",
    ".weight_s_channel",
    ".weight_codebook",
    ".input_scale",
    ".pre_quant_scale",
    "_tokenizer_json",
    ".inv_freq",
    ".adaln_t_table",
)

_ALWAYS_PRELOAD_PREFIXES = (
    "edm_vpred.",
)


def _load_libc_pread():
    """Return a GIL-releasing ctypes pread(2) binding, or None if unavailable."""
    if os.name != "posix":
        return None
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        pread_fn = libc.pread
        pread_fn.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64]
        pread_fn.restype = ctypes.c_ssize_t
        return pread_fn
    except OSError:
        return None


def _load_libc_fadvise():
    if not _IS_LINUX:
        return None
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        fadvise_fn = libc.posix_fadvise
        fadvise_fn.argtypes = [ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_int]
        fadvise_fn.restype = ctypes.c_int
        return fadvise_fn
    except (OSError, AttributeError):
        return None


_LIBC_PREAD = _load_libc_pread()
_LIBC_FADVISE = _load_libc_fadvise()


@dataclass(frozen=True, slots=True)
class DiskSlice:
    """Exact byte location and tensor geometry of a tensor inside a safetensors file."""

    path: str
    offset: int
    nbytes: int
    dtype: torch.dtype
    shape: tuple[int, ...]


def pread_into_ptr(fd: int, dst_ptr: int, nbytes: int, file_offset: int) -> None:
    """Read exactly nbytes from fd at file_offset directly into raw memory dst_ptr.

    Uses ctypes libc.pread(2) which releases the Python GIL, avoids intermediate
    bytes allocations, and is thread-safe for concurrent reads on the same fd.
    """
    if nbytes == 0:
        return

    if _LIBC_PREAD is not None:
        done = 0
        while done < nbytes:
            chunk = min(nbytes - done, _MAX_SINGLE_PREAD)
            ret = _LIBC_PREAD(fd, dst_ptr + done, chunk, file_offset + done)
            if ret > 0:
                done += ret
                continue
            if ret == 0:
                raise EOFError(
                    f"Unexpected EOF in pread at offset {file_offset + done} "
                    f"(read {done} of {nbytes} bytes)"
                )
            err = ctypes.get_errno()
            if err == errno.EINTR:
                continue
            raise OSError(err, os.strerror(err))
        return

    # Fallback when libc.pread is unavailable
    done = 0
    while done < nbytes:
        chunk = min(nbytes - done, _MAX_SINGLE_PREAD)
        data = os.pread(fd, chunk, file_offset + done)
        if not data:
            raise EOFError(
                f"Unexpected EOF in os.pread at offset {file_offset + done} "
                f"(read {done} of {nbytes} bytes)"
            )
        ctypes.memmove(dst_ptr + done, data, len(data))
        done += len(data)


def _apply_fd_cache_policy(fd: int, nocache: bool) -> None:
    if fcntl is None:
        return
    if _IS_DARWIN:
        try:
            fcntl.fcntl(fd, _F_NOCACHE, 1 if nocache else 0)
            if not nocache:
                fcntl.fcntl(fd, _F_RDAHEAD, 1)
        except OSError as exc:
            logger.debug("fcntl cache hint failed on fd %d: %s", fd, exc)


class DirectFilePool:
    """Thread-safe pool of open read-only file descriptors with macOS F_NOCACHE support."""

    def __init__(self, nocache: bool = True):
        self.nocache = nocache
        self._lock = threading.Lock()
        self._fds: dict[str, int] = {}

    def get_fd(self, path: str) -> int:
        fd = self._fds.get(path)
        if fd is not None:
            return fd
        with self._lock:
            fd = self._fds.get(path)
            if fd is not None:
                return fd
            fd = os.open(path, os.O_RDONLY)
            _apply_fd_cache_policy(fd, self.nocache)
            self._fds[path] = fd
            return fd

    def close(self) -> None:
        lock = getattr(self, "_lock", None)
        if lock is None:
            return
        with lock:
            for fd in self._fds.values():
                try:
                    os.close(fd)
                except OSError:
                    pass
            self._fds.clear()

    def __del__(self):
        self.close()

    def read_into_ptr(self, path: str, file_offset: int, dst_ptr: int, nbytes: int) -> None:
        fd = self.get_fd(path)
        pread_into_ptr(fd, dst_ptr, nbytes, file_offset)
        if self.nocache and _LIBC_FADVISE is not None and nbytes > 0:
            _LIBC_FADVISE(fd, file_offset, nbytes, _POSIX_FADV_DONTNEED)

    def read_batch(
        self,
        jobs: list[tuple[str, int, int, int]],
        executor: ThreadPoolExecutor | None = None,
        chunk_bytes: int = 16 * 1024 * 1024,
    ) -> None:
        """Read a batch of (path, file_offset, dst_ptr, nbytes) jobs in sequential order.

        Coalesces contiguous (fd, offset, dst_ptr) slices and fans out large transfers
        across the I/O thread pool to keep NVMe queue depth saturated under F_NOCACHE.
        """
        if not jobs:
            return

        resolved = [(self.get_fd(path), offset, dst_ptr, nbytes) for path, offset, dst_ptr, nbytes in jobs if nbytes > 0]
        if not resolved:
            return

        resolved.sort(key=lambda item: (item[0], item[1]))

        coalesced: list[tuple[int, int, int, int]] = []
        for fd, offset, dst_ptr, nbytes in resolved:
            if coalesced:
                p_fd, p_off, p_ptr, p_len = coalesced[-1]
                if p_fd == fd and p_off + p_len == offset and p_ptr + p_len == dst_ptr:
                    coalesced[-1] = (p_fd, p_off, p_ptr, p_len + nbytes)
                    continue
            coalesced.append((fd, offset, dst_ptr, nbytes))

        total_bytes = sum(item[3] for item in coalesced)
        if executor is None or total_bytes < chunk_bytes:
            for fd, offset, dst_ptr, nbytes in coalesced:
                pread_into_ptr(fd, dst_ptr, nbytes, offset)
        else:
            tasks: list[tuple[int, int, int, int]] = []
            for fd, offset, dst_ptr, nbytes in coalesced:
                if nbytes <= chunk_bytes:
                    tasks.append((fd, offset, dst_ptr, nbytes))
                else:
                    pos = 0
                    while pos < nbytes:
                        sz = min(chunk_bytes, nbytes - pos)
                        tasks.append((fd, offset + pos, dst_ptr + pos, sz))
                        pos += sz

            if len(tasks) == 1:
                fd, offset, dst_ptr, nbytes = tasks[0]
                pread_into_ptr(fd, dst_ptr, nbytes, offset)
            else:
                futures = []
                try:
                    for fd, offset, dst_ptr, nbytes in tasks:
                        futures.append(executor.submit(pread_into_ptr, fd, dst_ptr, nbytes, offset))
                    for fut in futures:
                        fut.result()
                except BaseException:
                    # The caller owns the raw pointers and may reuse them as soon as we exit.
                    # Drain all submitted reads, including after a partial submission failure.
                    wait(futures)
                    raise

        if self.nocache and _LIBC_FADVISE is not None:
            for fd, offset, _dst_ptr, nbytes in coalesced:
                _LIBC_FADVISE(fd, offset, nbytes, _POSIX_FADV_DONTNEED)

    def read_tensor(
        self,
        disk_slice: DiskSlice,
        executor: ThreadPoolExecutor | None = None,
    ) -> torch.Tensor:
        tensor = torch.empty(disk_slice.shape, dtype=disk_slice.dtype, device="cpu")
        if disk_slice.nbytes > 0:
            self.read_batch(
                [(disk_slice.path, disk_slice.offset, tensor.data_ptr(), disk_slice.nbytes)],
                executor=executor,
            )
        return tensor

    def read_embedding_rows(self, disk_slice: DiskSlice, row_indices: torch.Tensor) -> torch.Tensor:
        """Read only the requested rows of a 2D embedding table directly from SSD."""
        if len(disk_slice.shape) != 2:
            raise ValueError(f"Row-gather requires a 2D embedding weight, got shape {disk_slice.shape}")
        vocab_size, embed_dim = disk_slice.shape
        elem_size = disk_slice.dtype.itemsize
        row_bytes = embed_dim * elem_size

        flat_ids = row_indices.reshape(-1).to(device="cpu", dtype=torch.long)
        if flat_ids.numel() == 0:
            return torch.empty((*row_indices.shape, embed_dim), dtype=disk_slice.dtype, device="cpu")

        id_list = flat_ids.tolist()
        unique_sorted = sorted(set(id_list))
        for idx in unique_sorted:
            if idx < 0 or idx >= vocab_size:
                raise IndexError(f"Embedding index {idx} out of range for vocab size {vocab_size}")

        row_to_pos = {row_id: pos for pos, row_id in enumerate(unique_sorted)}
        unique_buf = torch.empty((len(unique_sorted), embed_dim), dtype=disk_slice.dtype, device="cpu")
        base_ptr = unique_buf.data_ptr()
        fd = self.get_fd(disk_slice.path)

        run_start = 0
        n_unique = len(unique_sorted)
        while run_start < n_unique:
            run_end = run_start + 1
            while run_end < n_unique and unique_sorted[run_end] == unique_sorted[run_end - 1] + 1:
                run_end += 1
            first_row = unique_sorted[run_start]
            count = run_end - run_start
            pread_into_ptr(
                fd,
                base_ptr + run_start * row_bytes,
                count * row_bytes,
                disk_slice.offset + first_row * row_bytes,
            )
            run_start = run_end

        if len(id_list) == n_unique and id_list == unique_sorted:
            return unique_buf.view(*row_indices.shape, embed_dim)

        remap = torch.tensor([row_to_pos[i] for i in id_list], dtype=torch.long, device="cpu")
        return unique_buf.index_select(0, remap).view(*row_indices.shape, embed_dim)


_FP8_SAFETENSORS_DTYPES = frozenset({"F8_E4M3", "F8_E5M2", "F8_E8M0"})
_FP8_QUANT_FORMATS = frozenset({"float8_e4m3fn", "float8_e5m2", "mxfp8"})
_INT8_QUANT_FORMAT = "int8_tensorwise"
_MAX_UNQUANTIZED_CLIP_COMPANION_BYTES = int(2.5 * (1024 ** 3))

_QUANT_CLASS_LOCK = threading.Lock()
_QUANT_CLASS_CACHE: dict[tuple[str, int, int], str] = {}
_QUANT_CLASS_CACHE_MAX = 512


def is_safetensors_path(path: str) -> bool:
    lower = path.lower()
    return lower.endswith(".safetensors") or lower.endswith(".sft")


def _read_safetensors_header_json(fd: int, real_path: str, file_size: int) -> tuple[dict, int]:
    """Read and decode only the JSON header of an open safetensors file descriptor."""
    if file_size < 8:
        raise ValueError(f"Safetensors file is truncated (size={file_size}): {real_path}")
    header_len_bytes = os.pread(fd, 8, 0)
    if len(header_len_bytes) < 8:
        raise ValueError(f"Safetensors header length incomplete: {real_path}")
    header_size = struct.unpack("<Q", header_len_bytes)[0]
    if header_size > _SAFETENSORS_MAX_HEADER_SIZE:
        raise ValueError(f"Safetensors header too large ({header_size} bytes): {real_path}")
    data_base_offset = 8 + header_size
    if data_base_offset > file_size:
        raise ValueError(f"Safetensors header extends past EOF: {real_path}")

    raw_header = bytearray()
    pos = 8
    remaining = header_size
    while remaining > 0:
        chunk = os.pread(fd, min(remaining, 16 * 1024 * 1024), pos)
        if not chunk:
            raise ValueError(f"Safetensors header truncated at byte {pos}: {real_path}")
        raw_header.extend(chunk)
        pos += len(chunk)
        remaining -= len(chunk)

    header = json.loads(raw_header.decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError(f"Invalid safetensors JSON header: {real_path}")
    return header, data_base_offset


def classify_safetensors_quant_path(path: str) -> str:
    """Classify a safetensors checkpoint without mmap'ing or reading weight payloads.

    Returns one of:
      - ``"int8"``: ComfyUI ``int8_tensorwise`` checkpoint (ConvRot or plain/per-row INT8)
        with non-empty ``I8`` weights and no FP8 or non-INT8 quantized layers.
      - ``"fp8"``: FP8 checkpoint (``float8_e4m3fn``, ``float8_e5m2``, ``mxfp8``, legacy
        ``scaled_fp8``, or raw ``F8_*`` weight tensors).
      - ``"other_quant"``: Non-INT8 quantization (e.g. ``nvfp4``, ``convrot_w4a4``,
        ``asym_w4a8_int8``, ``w6a8_int8``) or mixed incompatible quantization formats.
      - ``"unquantized"``: Plain BF16/FP16/FP32 checkpoint with no quantization metadata.
      - ``"unknown"``: Non-safetensors, missing, or unreadable file (fails closed).
    """
    if not isinstance(path, str) or not is_safetensors_path(path):
        return "unknown"
    try:
        real_path = os.path.realpath(path)
        st = os.stat(real_path)
    except OSError:
        return "unknown"

    cache_key = (real_path, st.st_mtime_ns, st.st_size)
    with _QUANT_CLASS_LOCK:
        cached = _QUANT_CLASS_CACHE.get(cache_key)
    if cached is not None:
        return cached

    result = _classify_safetensors_quant_uncached(real_path, st.st_size)
    with _QUANT_CLASS_LOCK:
        if len(_QUANT_CLASS_CACHE) >= _QUANT_CLASS_CACHE_MAX:
            _QUANT_CLASS_CACHE.clear()
        _QUANT_CLASS_CACHE[cache_key] = result
    return result


def _classify_safetensors_quant_uncached(real_path: str, file_size: int) -> str:
    try:
        fd = os.open(real_path, os.O_RDONLY)
    except OSError:
        return "unknown"

    try:
        header, data_base_offset = _read_safetensors_header_json(fd, real_path, file_size)
        data_size = file_size - data_base_offset
        metadata = header.get("__metadata__", {})
        if not isinstance(metadata, dict):
            metadata = {}

        has_i8_weight = False
        comfy_quant_ranges: list[tuple[int, int]] = []

        for name, info in header.items():
            if name == "__metadata__":
                continue
            if not isinstance(info, dict):
                return "unknown"
            dtype_str = info.get("dtype")
            offsets = info.get("data_offsets")
            if not isinstance(offsets, list) or len(offsets) != 2:
                return "unknown"
            start, end = int(offsets[0]), int(offsets[1])
            nbytes = end - start
            if start < 0 or nbytes < 0 or end > data_size:
                return "unknown"

            if dtype_str in _FP8_SAFETENSORS_DTYPES:
                return "fp8"
            if name == "scaled_fp8" or name.endswith(".scaled_fp8"):
                return "fp8"
            if name.endswith(".comfy_quant"):
                if 0 < nbytes <= 65536:
                    comfy_quant_ranges.append((data_base_offset + start, nbytes))
                continue
            if dtype_str == "I8" and nbytes > 0:
                has_i8_weight = True

        formats: set[str] = set()
        raw_qmeta = metadata.get("_quantization_metadata")
        if isinstance(raw_qmeta, str) and raw_qmeta.strip():
            qmeta = json.loads(raw_qmeta)
            layers = qmeta.get("layers", {}) if isinstance(qmeta, dict) else {}
            if isinstance(layers, dict):
                for layer_cfg in layers.values():
                    if isinstance(layer_cfg, dict):
                        fmt = layer_cfg.get("format")
                        if isinstance(fmt, str) and fmt:
                            if fmt in _FP8_QUANT_FORMATS:
                                return "fp8"
                            if fmt != _INT8_QUANT_FORMAT:
                                return "other_quant"
                            formats.add(fmt)

        if comfy_quant_ranges:
            comfy_quant_ranges.sort(key=lambda item: item[0])
            for off, nbytes in comfy_quant_ranges:
                blob = os.pread(fd, nbytes, off)
                if len(blob) != nbytes:
                    return "unknown"
                cfg = json.loads(blob.decode("utf-8"))
                if not isinstance(cfg, dict):
                    return "other_quant"
                fmt = cfg.get("format")
                if not isinstance(fmt, str) or not fmt:
                    return "other_quant"
                if fmt in _FP8_QUANT_FORMATS:
                    return "fp8"
                if fmt != _INT8_QUANT_FORMAT:
                    return "other_quant"
                formats.add(fmt)

        if formats == {_INT8_QUANT_FORMAT}:
            return "int8" if has_i8_weight else "other_quant"
        if formats:
            return "other_quant"
        return "unquantized"
    except Exception:
        return "unknown"
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def is_int8_safetensors(path: str) -> bool:
    """Return True only for ComfyUI INT8 (``int8_tensorwise``) safetensors checkpoints."""
    return classify_safetensors_quant_path(path) == "int8"


def is_int8_clip_paths(ckpt_paths: list[str], sizes: list[int] | None = None) -> bool:
    """Return True when a CLIP/text encoder file list belongs to the INT8 path.

    Single-file text encoders must be ``int8_tensorwise``. Multi-file text encoders
    (e.g. dual CLIP or LTXV text encoder + small BF16 connector) must contain at least
    one ``int8`` file, zero FP8 / other-quant files, and any unquantized companion file
    must be small (< 2.5 GiB and <= 25% of the INT8 file total).
    """
    if not ckpt_paths:
        return False

    if sizes is None:
        sizes = []
        for p in ckpt_paths:
            try:
                sizes.append(os.path.getsize(p))
            except OSError:
                return False

    kinds = [classify_safetensors_quant_path(p) for p in ckpt_paths]
    if any(k in ("fp8", "other_quant", "unknown") for k in kinds):
        return False

    if len(ckpt_paths) == 1:
        return kinds[0] == "int8"

    int8_bytes = sum(sz for k, sz in zip(kinds, sizes) if k == "int8")
    if int8_bytes <= 0:
        return False

    for k, sz in zip(kinds, sizes):
        if k == "unquantized":
            if sz >= _MAX_UNQUANTIZED_CLIP_COMPANION_BYTES or sz > int(0.25 * int8_bytes):
                return False
    return True


def parse_safetensors_header(path: str) -> tuple[dict[str, DiskSlice], dict[str, str]]:
    """Parse a safetensors header without mmap'ing or reading tensor payload bytes."""
    real_path = os.path.realpath(path)
    file_size = os.path.getsize(real_path)

    fd = os.open(real_path, os.O_RDONLY)
    try:
        header, data_base_offset = _read_safetensors_header_json(fd, real_path, file_size)
    finally:
        os.close(fd)

    metadata = header.get("__metadata__", {})
    if not isinstance(metadata, dict):
        metadata = {}

    data_size = file_size - data_base_offset
    slices: dict[str, DiskSlice] = {}

    for name, info in header.items():
        if name == "__metadata__":
            continue
        dtype_str = info["dtype"]
        dtype = _SAFETENSORS_DTYPES.get(dtype_str)
        if dtype is None:
            raise ValueError(f"Unsupported safetensors dtype '{dtype_str}' for tensor '{name}' in {real_path}")
        shape = tuple(int(dim) for dim in info["shape"])
        start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        if start < 0 or end < start or end > data_size:
            raise ValueError(f"Invalid data offsets [{start}, {end}] for tensor '{name}' in {real_path}")
        expected_nbytes = math.prod(shape) * dtype.itemsize
        if expected_nbytes != end - start:
            raise ValueError(
                f"Tensor '{name}' byte size mismatch: declared {end - start}, expected {expected_nbytes}"
            )
        slices[name] = DiskSlice(
            path=real_path,
            offset=data_base_offset + start,
            nbytes=end - start,
            dtype=dtype,
            shape=shape,
        )

    return slices, metadata


def _should_preload_to_cpu(name: str, disk_slice: DiskSlice, small_tensor_max_bytes: int) -> bool:
    if disk_slice.nbytes == 0 or disk_slice.nbytes <= small_tensor_max_bytes:
        return True
    if name in _ALWAYS_PRELOAD_EXACT:
        return True
    if name.endswith(_ALWAYS_PRELOAD_SUFFIXES):
        return True
    if name.startswith(_ALWAYS_PRELOAD_PREFIXES):
        return True
    return False


def is_safetensors_file(path: str) -> bool:
    """Return True if *path* has a safetensors extension."""
    lower = path.lower()
    return lower.endswith(".safetensors") or lower.endswith(".sft")


def load_meta_state_dict(
    path: str,
    file_pool: DirectFilePool,
    small_tensor_max_bytes: int = 256 * 1024,
    io_executor: ThreadPoolExecutor | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, str], dict[str, DiskSlice]]:
    """Build a ComfyUI-compatible state_dict with large tensors on the 'meta' device.

    Small tensors, quantization configs, scale scalars, and tokenizer payloads are
    read into CPU RAM so ComfyUI's model detection and quantization setup work
    without touching multi-gigabyte model weights. Every large weight tensor is
    created on 'meta' with its DiskSlice attached to its untyped storage.
    """
    slices, metadata = parse_safetensors_header(path)
    state_dict: dict[str, torch.Tensor] = {}
    preload_jobs: list[tuple[str, int, int, int]] = []
    preloaded_bytes = 0
    meta_bytes = 0

    for name, ds in slices.items():
        if _should_preload_to_cpu(name, ds, small_tensor_max_bytes):
            tensor = torch.empty(ds.shape, dtype=ds.dtype, device="cpu")
            if ds.nbytes > 0:
                preload_jobs.append((ds.path, ds.offset, tensor.data_ptr(), ds.nbytes))
            state_dict[name] = tensor
            preloaded_bytes += ds.nbytes
        else:
            tensor = torch.empty(ds.shape, dtype=ds.dtype, device="meta")
            tensor.untyped_storage()._apple_ssd_slice = ds
            state_dict[name] = tensor
            meta_bytes += ds.nbytes

    if preload_jobs:
        file_pool.read_batch(preload_jobs, executor=io_executor)

    logger.info(
        "[AppleSilicon-int8-Fast/streamer] Indexed %s: %.2f GB disk-backed (meta), %.1f MB preloaded small/meta tensors (%d keys)",
        os.path.basename(path),
        meta_bytes / (1024 ** 3),
        preloaded_bytes / (1024 ** 2),
        len(slices),
    )
    return state_dict, metadata, slices
