"""Patch: transparent zero-swap SSD model streaming for INT8 models too big for the Mac's RAM.

Wraps ``comfy.sd.load_diffusion_model``, ``comfy.sd.load_clip``, and
``comfy.sd.load_checkpoint_guess_config`` so huge INT8 models (such as MiniMax H3 and LTX 2.5
on a 48 GB Mac) stream automatically from SSD via F_NOCACHE pread(2) + fixed MPS ping-pong
buffers, while smaller models (such as Krea 2 on 48 GB) stay on the native resident path.
It is armed on every Apple Silicon Mac; the thresholds scale with RAM, so on a 128 GB Mac
only an INT8 model of about 39 GB or more leaves ComfyUI's standard loader.

Thresholds, resident RAM budgets, and free-RAM reserves are derived from
``(model_size + lora_size)`` and total system RAM in ``model_streamer/policy.py``.

Configuration precedence (highest to lowest):
  1. Environment variables (``AS_STREAM_*`` or ``ASFP8_STREAM_*``)
  2. Optional ``config.json`` in the custom node root directory
  3. Hardware-scaled Apple Silicon defaults (every Apple Silicon Mac;
     ``AS_STREAM_MAX_RAM_GB`` limits it to Macs with at most that much RAM)
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import os
import sys
import threading

import psutil
import torch

from . import _env
from .model_streamer.disk_io import (
    classify_safetensors_quant_path,
    is_int8_clip_paths,
    is_int8_safetensors,
    is_safetensors_file,
)
from .model_streamer.policy import DEFAULT_MAX_AUTO_RAM_GB, compute_auto_thresholds

logger = logging.getLogger("AppleSiliconStreamer")

TAG = "[AppleSilicon-int8-Fast/streamer]"
_CONFIG_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config.json")

_INSTALL_LOCK = threading.Lock()
_installed = False
_orig_load_diffusion_model = None
_orig_load_clip = None
_orig_load_checkpoint_guess_config = None
_orig_taehv_preview_decode = None

# Tile TAEHV/TAEH3 live-preview decodes on MPS once the latent exceeds 2048x2048 px
# (128x128 latent at 16x spatial). Untiled 6144x6144 previews estimate ~18.3 GiB and
# bloat the MPS allocator cache, causing ComfyUI's load_models_gpu() to evict the active
# diffusion model mid-sampling just to produce a 512 px thumbnail.
_TAEHV_PREVIEW_TILE = 128
_TAEHV_PREVIEW_OVERLAP = 16
_TAEHV_PREVIEW_MAX_LATENT_AREA = _TAEHV_PREVIEW_TILE * _TAEHV_PREVIEW_TILE

# Exposed at module level so tests can monkeypatch loaders cleanly.
load_streaming_diffusion_model = None
load_streaming_clip = None
load_streaming_checkpoint_full = None

_config_cache_mtime: float | None = None
_config_cache_data: dict[str, object] = {}

_TORCH_DTYPE_TO_NAME: dict[torch.dtype, str] = {
    torch.bfloat16: "bfloat16",
    torch.float16: "float16",
    torch.float32: "float32",
}

_FALSY = frozenset({"0", "off", "false", "no", "disabled"})
_TRUTHY = frozenset({"1", "on", "true", "yes", "enabled"})


@dataclass(slots=True)
class AutoStreamSettings:
    enabled: bool
    threshold_gb: float
    index_threshold_gb: float
    clip_threshold_gb: float
    resident_cache_gb: float
    clip_resident_cache_gb: float
    min_free_ram_gb: float | None
    async_prefetch: bool
    mps_buffer_slots: int
    io_threads: int
    use_nocache: bool
    unload_other_models: bool
    total_ram_gb: float
    max_ram_gb: float | None  # None: no RAM ceiling


def _load_json_config() -> dict[str, object]:
    global _config_cache_mtime, _config_cache_data
    try:
        st = os.stat(_CONFIG_PATH)
    except OSError:
        _config_cache_mtime = None
        _config_cache_data = {}
        return _config_cache_data

    if _config_cache_mtime == st.st_mtime:
        return _config_cache_data

    try:
        with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
            parsed = json.load(f)
        if isinstance(parsed, dict):
            _config_cache_data = parsed
        else:
            logger.warning("%s Ignoring non-object config.json at %s", TAG, _CONFIG_PATH)
            _config_cache_data = {}
    except Exception as exc:
        logger.warning("%s Failed to parse %s: %s", TAG, _CONFIG_PATH, exc)
        _config_cache_data = {}
    _config_cache_mtime = st.st_mtime
    return _config_cache_data


def _get_raw_setting(env_names: tuple[str, ...], json_key: str, default: object) -> object:
    for env_name in env_names:
        env_val = _env.get(env_name)
        if env_val is not None and env_val.strip() != "":
            return env_val.strip()
    cfg = _load_json_config()
    if json_key in cfg and cfg[json_key] is not None:
        return cfg[json_key]
    return default


def _parse_bool(val: object, default: bool) -> bool:
    if isinstance(val, bool):
        return val
    s = str(val).strip().lower()
    if s in _TRUTHY:
        return True
    if s in _FALSY:
        return False
    return default


def _parse_float(val: object, default: float) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _parse_int(val: object, default: int) -> int:
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _is_apple_silicon_mps() -> bool:
    return (
        sys.platform == "darwin"
        and hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    )


def _fmt_resident(gb: float) -> str:
    return "auto" if gb < 0 else f"{gb:.1f} GB"


def _fmt_min_free(gb: float | None) -> str:
    return "auto" if gb is None else f"{gb:.1f} GB"


def get_settings() -> AutoStreamSettings:
    """Resolve effective auto-streaming settings from env vars, optional config.json, and hardware defaults."""
    total_ram_gb = psutil.virtual_memory().total / (1024 ** 3)
    is_mps = _is_apple_silicon_mps()

    # Optional RAM ceiling: unset, "auto", "none" or <= 0 means every Apple Silicon Mac.
    raw_max_ram = _get_raw_setting(("AS_STREAM_MAX_RAM_GB", "ASFP8_STREAM_MAX_RAM_GB"), "max_ram_gb", "auto")
    max_ram_gb: float | None = DEFAULT_MAX_AUTO_RAM_GB
    if not (isinstance(raw_max_ram, str) and raw_max_ram.strip().lower() in ("auto", "none", "")):
        parsed_max = _parse_float(raw_max_ram, -1.0)
        max_ram_gb = parsed_max if parsed_max > 0 else None

    raw_enable = _get_raw_setting(("AS_STREAM_ENABLE", "ASFP8_STREAM_ENABLE"), "enable", "auto")
    force_enable: bool | None = None
    if not (isinstance(raw_enable, str) and raw_enable.strip().lower() == "auto"):
        force_enable = _parse_bool(raw_enable, False)

    auto_th = compute_auto_thresholds(
        total_ram_gb=total_ram_gb,
        max_auto_ram_gb=max_ram_gb,
        force_enable=force_enable if force_enable is not None else (None if is_mps else False),
    )
    enabled = auto_th.auto_active

    raw_threshold = _get_raw_setting(("AS_STREAM_THRESHOLD_GB", "ASFP8_STREAM_THRESHOLD_GB"), "threshold_gb", "auto")
    explicit_threshold = not (isinstance(raw_threshold, str) and raw_threshold.strip().lower() == "auto")
    if not explicit_threshold:
        threshold_gb = auto_th.diffusion_stream_gb
    else:
        threshold_gb = max(0.0, _parse_float(raw_threshold, auto_th.diffusion_stream_gb))

    raw_index_th = _get_raw_setting(
        ("AS_STREAM_INDEX_THRESHOLD_GB", "ASFP8_STREAM_INDEX_THRESHOLD_GB"),
        "index_threshold_gb",
        "auto",
    )
    if isinstance(raw_index_th, str) and raw_index_th.strip().lower() == "auto":
        # When threshold is auto, header-index models within 20% below threshold so attached
        # LoRAs can push (model + LoRA) over the streaming threshold; when user explicitly
        # sets threshold_gb, honor it directly as the index cutoff too.
        index_threshold_gb = threshold_gb if explicit_threshold else auto_th.diffusion_index_gb
    else:
        index_threshold_gb = min(threshold_gb, max(0.0, _parse_float(raw_index_th, auto_th.diffusion_index_gb)))

    raw_clip_threshold = _get_raw_setting(
        ("AS_STREAM_CLIP_THRESHOLD_GB", "ASFP8_STREAM_CLIP_THRESHOLD_GB"),
        "clip_threshold_gb",
        "auto",
    )
    if isinstance(raw_clip_threshold, str) and raw_clip_threshold.strip().lower() == "auto":
        clip_threshold_gb = threshold_gb if explicit_threshold else auto_th.clip_stream_gb
    else:
        clip_threshold_gb = max(0.0, _parse_float(raw_clip_threshold, auto_th.clip_stream_gb))

    raw_min_free = _get_raw_setting(("AS_STREAM_MIN_FREE_GB", "ASFP8_STREAM_MIN_FREE_GB"), "min_free_ram_gb", "auto")
    if isinstance(raw_min_free, str) and raw_min_free.strip().lower() == "auto":
        min_free_ram_gb: float | None = None
    else:
        parsed_mf = _parse_float(raw_min_free, 0.0)
        min_free_ram_gb = max(0.5, parsed_mf) if parsed_mf > 0 else None

    raw_resident = _get_raw_setting(("AS_STREAM_RESIDENT_GB", "ASFP8_STREAM_RESIDENT_GB"), "resident_cache_gb", "auto")
    if isinstance(raw_resident, str) and raw_resident.strip().lower() == "auto":
        resident_cache_gb = -1.0
    else:
        parsed_res = _parse_float(raw_resident, -1.0)
        resident_cache_gb = -1.0 if parsed_res < 0 else parsed_res

    raw_clip_resident = _get_raw_setting(
        ("AS_STREAM_CLIP_RESIDENT_GB", "ASFP8_STREAM_CLIP_RESIDENT_GB"),
        "clip_resident_cache_gb",
        0.0,
    )
    if isinstance(raw_clip_resident, str) and raw_clip_resident.strip().lower() == "auto":
        clip_resident_cache_gb = -1.0
    else:
        parsed_clip_res = _parse_float(raw_clip_resident, 0.0)
        clip_resident_cache_gb = -1.0 if parsed_clip_res < 0 else parsed_clip_res

    async_prefetch = _parse_bool(
        _get_raw_setting(("AS_STREAM_PREFETCH", "ASFP8_STREAM_PREFETCH"), "async_prefetch", True), True
    )

    default_slots = 1 if total_ram_gb <= 16.5 else 2
    raw_slots = _get_raw_setting(("AS_STREAM_SLOTS", "ASFP8_STREAM_SLOTS"), "mps_buffer_slots", "auto")
    if isinstance(raw_slots, str) and raw_slots.strip().lower() == "auto":
        mps_buffer_slots = default_slots
    else:
        mps_buffer_slots = max(1, min(2, _parse_int(raw_slots, default_slots)))

    io_threads = max(
        1, min(8, _parse_int(_get_raw_setting(("AS_STREAM_IO_THREADS", "ASFP8_STREAM_IO_THREADS"), "io_threads", 4), 4))
    )
    use_nocache = _parse_bool(
        _get_raw_setting(("AS_STREAM_NOCACHE", "ASFP8_STREAM_NOCACHE"), "use_nocache", True), True
    )
    unload_other_models = _parse_bool(
        _get_raw_setting(("AS_STREAM_UNLOAD_OTHERS", "ASFP8_STREAM_UNLOAD_OTHERS"), "unload_other_models", True), True
    )

    return AutoStreamSettings(
        enabled=enabled,
        threshold_gb=threshold_gb,
        index_threshold_gb=index_threshold_gb,
        clip_threshold_gb=clip_threshold_gb,
        resident_cache_gb=resident_cache_gb,
        clip_resident_cache_gb=clip_resident_cache_gb,
        min_free_ram_gb=min_free_ram_gb,
        async_prefetch=async_prefetch,
        mps_buffer_slots=mps_buffer_slots,
        io_threads=io_threads,
        use_nocache=use_nocache,
        unload_other_models=unload_other_models,
        total_ram_gb=total_ram_gb,
        max_ram_gb=max_ram_gb,
    )


def _stream_config_from_settings(
    settings: AutoStreamSettings,
    resident_gb: float,
    role: str,
    threshold_gb: float,
):
    from .model_streamer.streamer import StreamConfig

    return StreamConfig(
        resident_cache_gb=resident_gb,
        min_free_ram_gb=settings.min_free_ram_gb,
        async_prefetch=settings.async_prefetch,
        io_threads=settings.io_threads,
        mps_buffer_slots=settings.mps_buffer_slots,
        use_nocache=settings.use_nocache,
        unload_other_models=settings.unload_other_models,
        role=role,
        stream_threshold_gb=threshold_gb,
    )


def _safe_file_size(path: str) -> int | None:
    try:
        return os.path.getsize(path)
    except OSError:
        return None


def _resolve_device_from_options(model_options: dict | None) -> str | None:
    if not model_options:
        return "auto"
    load_dev = model_options.get("load_device")
    if load_dev is None:
        return "auto"
    dev = torch.device(load_dev)
    if dev.type == "cpu":
        return "cpu"
    if dev.type == "mps":
        return "mps"
    return None


_FP8_TORCH_DTYPES = frozenset(
    dt
    for name in ("float8_e4m3fn", "float8_e5m2", "float8_e8m0fnu")
    if (dt := getattr(torch, name, None)) is not None
)


def _has_non_int8_model_options(model_options: dict | None) -> bool:
    """True when model_options explicitly requests FP8 or another non-INT8 path."""
    if not model_options:
        return False
    if model_options.get("fp8_optimizations"):
        return True
    for key in ("dtype", "weight_dtype"):
        dt = model_options.get(key)
        if dt in _FP8_TORCH_DTYPES:
            return True
    return False


def _resolve_dtype_from_options(model_options: dict | None) -> str:
    if not model_options:
        return "auto"
    dt = model_options.get("dtype", model_options.get("weight_dtype"))
    if isinstance(dt, torch.dtype):
        return _TORCH_DTYPE_TO_NAME.get(dt, "auto")
    return "auto"


def _ensure_loaders_bound():
    global load_streaming_diffusion_model, load_streaming_clip, load_streaming_checkpoint_full
    if load_streaming_diffusion_model is None:
        from .model_streamer import loaders as _loaders
        load_streaming_diffusion_model = _loaders.load_streaming_diffusion_model
        load_streaming_clip = _loaders.load_streaming_clip
        load_streaming_checkpoint_full = _loaders.load_streaming_checkpoint_full


def _patched_load_diffusion_model(unet_path, model_options={}, disable_dynamic=False):
    from .model_streamer.loaders import is_auto_hook_bypassed

    if is_auto_hook_bypassed() or not isinstance(unet_path, str) or not is_safetensors_file(unet_path):
        return _orig_load_diffusion_model(unet_path, model_options=model_options, disable_dynamic=disable_dynamic)

    settings = get_settings()
    if not settings.enabled:
        return _orig_load_diffusion_model(unet_path, model_options=model_options, disable_dynamic=disable_dynamic)

    if model_options and model_options.get("custom_operations") is not None:
        return _orig_load_diffusion_model(unet_path, model_options=model_options, disable_dynamic=disable_dynamic)

    if _has_non_int8_model_options(model_options):
        return _orig_load_diffusion_model(unet_path, model_options=model_options, disable_dynamic=disable_dynamic)

    device_str = _resolve_device_from_options(model_options)
    if device_str is None:
        return _orig_load_diffusion_model(unet_path, model_options=model_options, disable_dynamic=disable_dynamic)

    size_bytes = _safe_file_size(unet_path)
    index_bytes = int(settings.index_threshold_gb * (1024 ** 3))
    if size_bytes is None or size_bytes < index_bytes:
        return _orig_load_diffusion_model(unet_path, model_options=model_options, disable_dynamic=disable_dynamic)

    quant_kind = classify_safetensors_quant_path(unet_path)
    if quant_kind != "int8":
        logger.debug(
            "%s Skipping non-INT8 diffusion model %s (detected=%s); using standard ComfyUI loader.",
            TAG,
            os.path.basename(unet_path),
            quant_kind,
        )
        return _orig_load_diffusion_model(unet_path, model_options=model_options, disable_dynamic=disable_dynamic)

    _ensure_loaders_bound()
    compute_dtype = _resolve_dtype_from_options(model_options)
    cfg = _stream_config_from_settings(settings, settings.resident_cache_gb, role="diffusion", threshold_gb=settings.threshold_gb)
    logger.info(
        "%s Indexing diffusion model %s for SSD streaming (%.2f GB >= %.1f GB index / %.1f GB stream threshold; resident=%s, min_free=%s)",
        TAG,
        os.path.basename(unet_path),
        size_bytes / (1024 ** 3),
        settings.index_threshold_gb,
        settings.threshold_gb,
        _fmt_resident(cfg.resident_cache_gb),
        _fmt_min_free(cfg.min_free_ram_gb),
    )
    return load_streaming_diffusion_model(
        unet_path=unet_path,
        compute_dtype=compute_dtype,
        device=device_str,
        config=cfg,
    )


def _patched_load_clip(
    ckpt_paths,
    embedding_directory=None,
    clip_type=None,
    model_options={},
    disable_dynamic=False,
):
    import comfy.sd
    from .model_streamer.loaders import is_auto_hook_bypassed

    if clip_type is None:
        clip_type = comfy.sd.CLIPType.STABLE_DIFFUSION

    if (
        is_auto_hook_bypassed()
        or not ckpt_paths
        or not all(isinstance(p, str) and is_safetensors_file(p) for p in ckpt_paths)
    ):
        return _orig_load_clip(
            ckpt_paths,
            embedding_directory=embedding_directory,
            clip_type=clip_type,
            model_options=model_options,
            disable_dynamic=disable_dynamic,
        )

    settings = get_settings()
    if not settings.enabled:
        return _orig_load_clip(
            ckpt_paths,
            embedding_directory=embedding_directory,
            clip_type=clip_type,
            model_options=model_options,
            disable_dynamic=disable_dynamic,
        )

    if model_options and model_options.get("custom_operations") is not None:
        return _orig_load_clip(
            ckpt_paths,
            embedding_directory=embedding_directory,
            clip_type=clip_type,
            model_options=model_options,
            disable_dynamic=disable_dynamic,
        )

    if _has_non_int8_model_options(model_options):
        return _orig_load_clip(
            ckpt_paths,
            embedding_directory=embedding_directory,
            clip_type=clip_type,
            model_options=model_options,
            disable_dynamic=disable_dynamic,
        )

    device_str = _resolve_device_from_options(model_options)
    if device_str is None:
        return _orig_load_clip(
            ckpt_paths,
            embedding_directory=embedding_directory,
            clip_type=clip_type,
            model_options=model_options,
            disable_dynamic=disable_dynamic,
        )

    sizes = [_safe_file_size(p) for p in ckpt_paths]
    if any(s is None for s in sizes):
        return _orig_load_clip(
            ckpt_paths,
            embedding_directory=embedding_directory,
            clip_type=clip_type,
            model_options=model_options,
            disable_dynamic=disable_dynamic,
        )

    total_bytes = sum(sizes)
    threshold_bytes = int(settings.clip_threshold_gb * (1024 ** 3))
    if total_bytes < threshold_bytes:
        return _orig_load_clip(
            ckpt_paths,
            embedding_directory=embedding_directory,
            clip_type=clip_type,
            model_options=model_options,
            disable_dynamic=disable_dynamic,
        )

    if not is_int8_clip_paths(list(ckpt_paths), sizes=sizes):
        logger.debug(
            "%s Skipping non-INT8 text encoder %s; using standard ComfyUI loader.",
            TAG,
            ", ".join(os.path.basename(p) for p in ckpt_paths),
        )
        return _orig_load_clip(
            ckpt_paths,
            embedding_directory=embedding_directory,
            clip_type=clip_type,
            model_options=model_options,
            disable_dynamic=disable_dynamic,
        )

    _ensure_loaders_bound()
    cfg = _stream_config_from_settings(settings, settings.clip_resident_cache_gb, role="clip", threshold_gb=settings.clip_threshold_gb)
    names = ", ".join(os.path.basename(p) for p in ckpt_paths)
    logger.info(
        "%s Streaming text encoder %s (%.2f GB >= %.1f GB threshold; device=%s, resident=%s)",
        TAG,
        names,
        total_bytes / (1024 ** 3),
        settings.clip_threshold_gb,
        device_str,
        _fmt_resident(cfg.resident_cache_gb),
    )
    return load_streaming_clip(
        ckpt_paths=list(ckpt_paths),
        clip_type=clip_type,
        device=device_str,
        config=cfg,
        embedding_directory=embedding_directory,
    )


def _patched_load_checkpoint_guess_config(
    ckpt_path,
    output_vae=True,
    output_clip=True,
    output_clipvision=False,
    embedding_directory=None,
    output_model=True,
    model_options={},
    te_model_options={},
    disable_dynamic=False,
):
    from .model_streamer.loaders import is_auto_hook_bypassed

    if is_auto_hook_bypassed() or not isinstance(ckpt_path, str) or not is_safetensors_file(ckpt_path):
        return _orig_load_checkpoint_guess_config(
            ckpt_path,
            output_vae=output_vae,
            output_clip=output_clip,
            output_clipvision=output_clipvision,
            embedding_directory=embedding_directory,
            output_model=output_model,
            model_options=model_options,
            te_model_options=te_model_options,
            disable_dynamic=disable_dynamic,
        )

    settings = get_settings()
    if not settings.enabled:
        return _orig_load_checkpoint_guess_config(
            ckpt_path,
            output_vae=output_vae,
            output_clip=output_clip,
            output_clipvision=output_clipvision,
            embedding_directory=embedding_directory,
            output_model=output_model,
            model_options=model_options,
            te_model_options=te_model_options,
            disable_dynamic=disable_dynamic,
        )

    if (model_options and model_options.get("custom_operations") is not None) or (
        te_model_options and te_model_options.get("custom_operations") is not None
    ) or _has_non_int8_model_options(model_options) or _has_non_int8_model_options(te_model_options):
        return _orig_load_checkpoint_guess_config(
            ckpt_path,
            output_vae=output_vae,
            output_clip=output_clip,
            output_clipvision=output_clipvision,
            embedding_directory=embedding_directory,
            output_model=output_model,
            model_options=model_options,
            te_model_options=te_model_options,
            disable_dynamic=disable_dynamic,
        )

    device_str = _resolve_device_from_options(model_options)
    if device_str is None:
        return _orig_load_checkpoint_guess_config(
            ckpt_path,
            output_vae=output_vae,
            output_clip=output_clip,
            output_clipvision=output_clipvision,
            embedding_directory=embedding_directory,
            output_model=output_model,
            model_options=model_options,
            te_model_options=te_model_options,
            disable_dynamic=disable_dynamic,
        )

    size_bytes = _safe_file_size(ckpt_path)
    index_bytes = int(settings.index_threshold_gb * (1024 ** 3))
    if size_bytes is None or size_bytes < index_bytes or not is_int8_safetensors(ckpt_path):
        return _orig_load_checkpoint_guess_config(
            ckpt_path,
            output_vae=output_vae,
            output_clip=output_clip,
            output_clipvision=output_clipvision,
            embedding_directory=embedding_directory,
            output_model=output_model,
            model_options=model_options,
            te_model_options=te_model_options,
            disable_dynamic=disable_dynamic,
        )

    _ensure_loaders_bound()
    compute_dtype = _resolve_dtype_from_options(model_options)
    diff_cfg = _stream_config_from_settings(settings, settings.resident_cache_gb, role="diffusion", threshold_gb=settings.threshold_gb)
    clip_cfg = _stream_config_from_settings(settings, settings.clip_resident_cache_gb, role="clip", threshold_gb=settings.clip_threshold_gb)
    logger.info(
        "%s Indexing checkpoint %s for SSD streaming (%.2f GB >= %.1f GB index / %.1f GB stream threshold; resident=%s, clip_resident=%s)",
        TAG,
        os.path.basename(ckpt_path),
        size_bytes / (1024 ** 3),
        settings.index_threshold_gb,
        settings.threshold_gb,
        _fmt_resident(diff_cfg.resident_cache_gb),
        _fmt_resident(clip_cfg.resident_cache_gb),
    )
    return load_streaming_checkpoint_full(
        ckpt_path=ckpt_path,
        output_vae=output_vae,
        output_clip=output_clip,
        output_clipvision=output_clipvision,
        output_model=output_model,
        compute_dtype=compute_dtype,
        device=device_str,
        config=diff_cfg,
        clip_config=clip_cfg,
        embedding_directory=embedding_directory,
    )


def _patched_taehv_preview_decode(self, x0):
    """Tile large-canvas TAEHV/TAEH3 live previews on MPS so they never evict the sampler's model."""
    samples = x0[:1, :, :1]
    taesd = getattr(self, "taesd", None)
    dev_type = getattr(getattr(taesd, "device", None), "type", None)
    if (
        dev_type == "mps"
        and samples.ndim >= 5
        and samples.shape[-2] * samples.shape[-1] > _TAEHV_PREVIEW_MAX_LATENT_AREA
        and hasattr(taesd, "decode_tiled")
    ):
        import latent_preview

        try:
            x_sample = taesd.decode_tiled(
                samples,
                tile_x=_TAEHV_PREVIEW_TILE,
                tile_y=_TAEHV_PREVIEW_TILE,
                overlap=_TAEHV_PREVIEW_OVERLAP,
            )[0][0]
            return latent_preview.preview_to_image(x_sample, do_scale=False)
        except Exception as exc:
            logger.debug("%s Tiled TAEHV preview fallback failed (%s); using default preview decode.", TAG, exc)
        finally:
            try:
                torch.mps.empty_cache()
            except Exception:
                pass
    return _orig_taehv_preview_decode(self, x0)


def is_installed() -> bool:
    return _installed


def install() -> bool:
    """Install transparent auto-streaming wrappers on comfy.sd.load_* (idempotent)."""
    global _installed
    global _orig_load_diffusion_model, _orig_load_clip, _orig_load_checkpoint_guess_config
    global _orig_taehv_preview_decode

    with _INSTALL_LOCK:
        if _installed:
            return True

        settings = get_settings()
        if not settings.enabled:
            if (
                _is_apple_silicon_mps()
                and settings.max_ram_gb is not None
                and settings.total_ram_gb > settings.max_ram_gb
            ):
                print(
                    f"{TAG} Inactive on {settings.total_ram_gb:.0f} GB RAM "
                    f"(AS_STREAM_MAX_RAM_GB={settings.max_ram_gb:g} limits auto-streaming to smaller Macs; "
                    f"unset it or set AS_STREAM_ENABLE=1 to turn it on, or use the explicit SSD Stream loader nodes).",
                    flush=True,
                )
            else:
                logger.info("%s Disabled (AS_STREAM_ENABLE=0 or non-MPS platform); explicit loader nodes remain available.", TAG)
            return False

        try:
            import comfy.sd
        except Exception:
            return False

        _ensure_loaders_bound()
        _orig_load_diffusion_model = comfy.sd.load_diffusion_model
        _orig_load_clip = comfy.sd.load_clip
        _orig_load_checkpoint_guess_config = comfy.sd.load_checkpoint_guess_config

        comfy.sd.load_diffusion_model = _patched_load_diffusion_model
        comfy.sd.load_clip = _patched_load_clip
        comfy.sd.load_checkpoint_guess_config = _patched_load_checkpoint_guess_config

        try:
            import latent_preview

            cls = getattr(latent_preview, "TAEHVPreviewerImpl", None)
            if cls is not None and _orig_taehv_preview_decode is None:
                _orig_taehv_preview_decode = cls.decode_latent_to_preview
                cls.decode_latent_to_preview = _patched_taehv_preview_decode
        except Exception as exc:
            logger.debug("%s Could not wrap TAEHVPreviewerImpl (%s); continuing.", TAG, exc)

        _installed = True

        print(
            f"{TAG} Active on Apple Silicon ({settings.total_ram_gb:.0f} GB RAM, INT8-only): "
            f"stream_threshold={settings.threshold_gb:.1f} GB (index>={settings.index_threshold_gb:.1f} GB, "
            f"CLIP>={settings.clip_threshold_gb:.1f} GB), "
            f"resident={_fmt_resident(settings.resident_cache_gb)} (CLIP={_fmt_resident(settings.clip_resident_cache_gb)}), "
            f"min_free={_fmt_min_free(settings.min_free_ram_gb)}, slots={settings.mps_buffer_slots}, "
            f"prefetch={'ON' if settings.async_prefetch else 'OFF'}, "
            f"F_NOCACHE={'ON' if settings.use_nocache else 'OFF'} "
            f"(set AS_STREAM_ENABLE=0 to disable).",
            flush=True,
        )
        return True


def uninstall() -> None:
    """Restore the original comfy.sd.load_* functions."""
    global _installed
    global _orig_load_diffusion_model, _orig_load_clip, _orig_load_checkpoint_guess_config
    global _orig_taehv_preview_decode

    with _INSTALL_LOCK:
        if not _installed:
            return
        try:
            import comfy.sd
            if _orig_load_diffusion_model is not None:
                comfy.sd.load_diffusion_model = _orig_load_diffusion_model
            if _orig_load_clip is not None:
                comfy.sd.load_clip = _orig_load_clip
            if _orig_load_checkpoint_guess_config is not None:
                comfy.sd.load_checkpoint_guess_config = _orig_load_checkpoint_guess_config
        except Exception:
            pass
        try:
            import latent_preview

            cls = getattr(latent_preview, "TAEHVPreviewerImpl", None)
            if cls is not None and _orig_taehv_preview_decode is not None:
                cls.decode_latent_to_preview = _orig_taehv_preview_decode
        except Exception:
            pass
        _orig_load_diffusion_model = None
        _orig_load_clip = None
        _orig_load_checkpoint_guess_config = None
        _orig_taehv_preview_decode = None
        _installed = False
