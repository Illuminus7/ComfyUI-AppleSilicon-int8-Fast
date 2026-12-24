"""Zero-copy SSD-streaming loaders for ComfyUI Diffusion Models, CLIP/Text Encoders, and Checkpoints."""

from __future__ import annotations

from contextlib import contextmanager
import dataclasses
import functools
import logging
import threading

import torch

import comfy.checkpoint_convert
import comfy.clip_vision
import comfy.hooks
import comfy.model_detection
import comfy.model_management
import comfy.sd
import comfy.utils

from .arena import device_supports_dtype
from .disk_io import (
    DirectFilePool,
    DiskSlice,
    classify_safetensors_quant_path,
    is_int8_clip_paths,
    is_safetensors_file,
    load_meta_state_dict,
)
from .streamer import (
    StreamConfig,
    StreamingEngine,
    StreamingModelPatcher,
    _restore_mixed_precision_device,
    _set_mixed_precision_device,
    collect_disk_bindings,
    snapshot_disk_slices,
)

logger = logging.getLogger("AppleSiliconStreamer")

_CLIP_INTERCEPT_LOCK = threading.Lock()
_HOOK_BYPASS = threading.local()


def is_auto_hook_bypassed() -> bool:
    return getattr(_HOOK_BYPASS, "depth", 0) > 0


@contextmanager
def bypass_auto_hooks():
    """Temporarily bypass auto-streaming monkey patches on comfy.sd.load_* in the current thread."""
    depth = getattr(_HOOK_BYPASS, "depth", 0)
    _HOOK_BYPASS.depth = depth + 1
    try:
        yield
    finally:
        _HOOK_BYPASS.depth = depth


_DTYPE_MAP: dict[str, torch.dtype | None] = {
    "auto": None,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def resolve_target_device(device_option: str = "auto") -> torch.device:
    if device_option == "cpu":
        return torch.device("cpu")
    if device_option == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS device was requested, but PyTorch MPS is not available on this machine.")
        return torch.device("mps")
    return comfy.model_management.get_torch_device()


def _parse_compute_dtype(dtype_option: str) -> torch.dtype | None:
    if dtype_option not in _DTYPE_MAP:
        raise ValueError(f"Unsupported compute_dtype '{dtype_option}'. Expected one of {list(_DTYPE_MAP)}.")
    return _DTYPE_MAP[dtype_option]


def _pick_supported_compute_dtype(device: torch.device, candidate: torch.dtype) -> torch.dtype:
    if device_supports_dtype(device, candidate):
        return candidate
    if device.type == "mps":
        if comfy.model_management.should_use_bf16(device):
            return torch.bfloat16
        return torch.float16
    return torch.float32


def _with_role(config: StreamConfig | None, role: str) -> StreamConfig:
    if config is None:
        return StreamConfig(role=role)
    if config.role == role:
        return config
    return dataclasses.replace(config, role=role)


def _index_clip_disk_slices(
    cond_stage_model: torch.nn.Module,
    raw_slices: dict[str, DiskSlice],
) -> dict[str, DiskSlice]:
    """Expand unprefixed CLIP checkpoint keys to match sub-transformer module prefixes."""
    expanded = dict(raw_slices)
    for child_name, child_mod in cond_stage_model.named_children():
        if hasattr(child_mod, "transformer"):
            prefix = f"{child_name}.transformer."
            for k, ds in raw_slices.items():
                expanded.setdefault(prefix + k, ds)
    return expanded


def _build_streaming_diffusion_patcher(
    sd: dict[str, torch.Tensor],
    metadata: dict[str, str] | None,
    model_config,
    diffusion_model_prefix: str,
    parameters: int,
    weight_dtype: torch.dtype | None,
    compute_dtype: str,
    device: str,
    config: StreamConfig,
) -> StreamingModelPatcher:
    config = _with_role(config, "diffusion")
    load_device = resolve_target_device(device)
    offload_device = torch.device("cpu")

    unet_weight_dtype = list(model_config.supported_inference_dtypes)
    if model_config.quant_config is not None:
        weight_dtype = None

    requested_dtype = _parse_compute_dtype(compute_dtype)
    if requested_dtype is not None:
        unet_dtype = requested_dtype
    else:
        unet_dtype = comfy.model_management.unet_dtype(
            model_params=parameters,
            supported_dtypes=unet_weight_dtype,
            weight_dtype=weight_dtype,
        )

    if model_config.quant_config is not None:
        manual_cast_dtype = comfy.model_management.unet_manual_cast(
            None, load_device, model_config.supported_inference_dtypes
        )
    else:
        manual_cast_dtype = comfy.model_management.unet_manual_cast(
            unet_dtype, load_device, model_config.supported_inference_dtypes
        )

    if requested_dtype is not None:
        if manual_cast_dtype is not None or (weight_dtype is not None and requested_dtype != weight_dtype):
            manual_cast_dtype = requested_dtype
        if not device_supports_dtype(load_device, unet_dtype):
            unet_dtype = _pick_supported_compute_dtype(load_device, requested_dtype)
    elif not device_supports_dtype(load_device, unet_dtype):
        safe_dt = _pick_supported_compute_dtype(load_device, unet_dtype)
        if manual_cast_dtype is None:
            manual_cast_dtype = safe_dt
        unet_dtype = safe_dt

    model_config.set_inference_dtype(unet_dtype, manual_cast_dtype, device=load_device)

    model = model_config.get_model(sd, diffusion_model_prefix, device=offload_device)

    to_load: dict[str, torch.Tensor] = {}
    for k in list(sd.keys()):
        if k.startswith(diffusion_model_prefix):
            to_load[k[len(diffusion_model_prefix):]] = sd.pop(k)

    to_load = model.model_config.process_unet_state_dict(to_load)
    disk_slice_by_key = snapshot_disk_slices(to_load)

    saved_mp_devices = _set_mixed_precision_device(model.diffusion_model, None)
    try:
        missing, unexpected = model.diffusion_model.load_state_dict(to_load, strict=False, assign=True)
    finally:
        _restore_mixed_precision_device(saved_mp_devices, fallback_device=offload_device)
    del to_load

    if missing:
        logger.warning("[AppleSilicon-int8-Fast/streamer] unet missing keys (%d): %s", len(missing), missing[:10])
    if unexpected:
        logger.debug("[AppleSilicon-int8-Fast/streamer] unet unexpected keys (%d): %s", len(unexpected), unexpected[:10])

    bindings = collect_disk_bindings(
        model.diffusion_model,
        disk_slice_by_key,
        key_prefix="diffusion_model.",
    )

    file_pool = DirectFilePool(nocache=config.use_nocache)
    effective_compute_dtype = _pick_supported_compute_dtype(load_device, manual_cast_dtype or unet_dtype)
    engine = StreamingEngine(
        model=model,
        bindings=bindings,
        file_pool=file_pool,
        config=config,
        default_compute_dtype=effective_compute_dtype,
    )
    patcher = StreamingModelPatcher(
        model=model,
        load_device=load_device,
        offload_device=offload_device,
        stream_engine=engine,
        stream_config=config,
    )
    if requested_dtype is not None and weight_dtype is not None and requested_dtype != weight_dtype:
        patcher.set_model_compute_dtype(requested_dtype)

    logger.info(
        "[AppleSilicon-int8-Fast/streamer] Indexed diffusion model %s: %.2f GB on SSD (%d bindings, %d stream groups, target=%s, dtype=%s)",
        model.__class__.__name__,
        engine.total_disk_bytes() / (1024 ** 3),
        len(bindings),
        len(engine.all_groups),
        load_device,
        effective_compute_dtype,
    )
    return patcher


def load_streaming_diffusion_model(
    unet_path: str,
    compute_dtype: str = "auto",
    device: str = "auto",
    config: StreamConfig | None = None,
) -> StreamingModelPatcher:
    """Load a diffusion model safetensors checkpoint in SSD-streaming mode."""
    config = _with_role(config, "diffusion")
    quant_kind = classify_safetensors_quant_path(unet_path) if is_safetensors_file(unet_path) else "non_safetensors"
    if quant_kind != "int8":
        logger.warning(
            "[AppleSilicon-int8-Fast/streamer] '%s' is not an INT8 (int8_tensorwise) checkpoint "
            "(detected=%s); falling back to standard ComfyUI loader.",
            unet_path,
            quant_kind,
        )
        opts = {}
        dt = _parse_compute_dtype(compute_dtype)
        if dt is not None:
            opts["dtype"] = dt
        with bypass_auto_hooks():
            return comfy.sd.load_diffusion_model(unet_path, model_options=opts)

    init_pool = DirectFilePool(nocache=config.use_nocache)
    try:
        sd, metadata, _ = load_meta_state_dict(
            unet_path,
            file_pool=init_pool,
            small_tensor_max_bytes=config.small_tensor_max_bytes,
        )
    finally:
        init_pool.close()

    sd, metadata = comfy.utils.convert_old_quants(sd, "", metadata=metadata)
    diffusion_model_prefix = comfy.model_detection.unet_prefix_from_state_dict(sd)
    temp_sd = comfy.utils.state_dict_prefix_replace(sd, {diffusion_model_prefix: ""}, filter_keys=True)
    if len(temp_sd) > 0:
        sd = temp_sd
        sd, metadata = comfy.utils.convert_old_quants(sd, "", metadata=metadata)

    parameters = comfy.utils.calculate_parameters(sd)
    weight_dtype = comfy.utils.weight_dtype(sd)
    model_config = comfy.model_detection.model_config_from_unet(sd, "", metadata=metadata)

    if model_config is None:
        model_config = comfy.model_detection.model_config_from_diffusers_unet(sd)
        if model_config is not None:
            diffusers_keys = comfy.utils.unet_to_diffusers(model_config.unet_config)
            new_sd = {}
            for k, dst_k in diffusers_keys.items():
                if k in sd:
                    new_sd[dst_k] = sd.pop(k)
            sd = new_sd
        else:
            logger.warning(
                "[AppleSilicon-int8-Fast/streamer] '%s' requires eager format conversion; "
                "falling back to standard ComfyUI loader.",
                unet_path,
            )
            opts = {}
            dt = _parse_compute_dtype(compute_dtype)
            if dt is not None:
                opts["dtype"] = dt
            with bypass_auto_hooks():
                return comfy.sd.load_diffusion_model(unet_path, model_options=opts)

    patcher = _build_streaming_diffusion_patcher(
        sd=sd,
        metadata=metadata,
        model_config=model_config,
        diffusion_model_prefix="",
        parameters=parameters,
        weight_dtype=weight_dtype,
        compute_dtype=compute_dtype,
        device=device,
        config=config,
    )
    patcher.cached_patcher_init = (load_streaming_diffusion_model, (unet_path, compute_dtype, device, config))
    return patcher


def _hook_clip_generate() -> None:
    """Tell a streamed text encoder when it generates text (see StreamingEngine.generation)."""
    stock = getattr(comfy.sd.CLIP, "generate", None)
    if stock is None or getattr(stock, "_asfp8_streamer", False):
        return

    @functools.wraps(stock)
    def generate(self, *args, **kwargs):
        engine = getattr(getattr(self, "patcher", None), "stream_engine", None)
        if engine is None:
            return stock(self, *args, **kwargs)
        with engine.generation():
            return stock(self, *args, **kwargs)

    generate._asfp8_streamer = True
    comfy.sd.CLIP.generate = generate


def _build_streaming_clip(
    target,
    load_device: torch.device,
    config: StreamConfig,
    embedding_directory=None,
    tokenizer_data: dict | None = None,
    parameters: int = 0,
    state_dict=None,
    model_options: dict | None = None,
    full_model: bool = False,
) -> comfy.sd.CLIP:
    config = _with_role(config, "clip")
    _hook_clip_generate()
    tokenizer_data = tokenizer_data or {}
    model_options = model_options or {}
    offload_device = torch.device("cpu")

    clip_obj = comfy.sd.CLIP(no_init=True)
    params = target.params.copy()

    dtype = model_options.get("dtype", None)
    if dtype is None:
        dtype = comfy.model_management.text_encoder_dtype(load_device)

    params["dtype"] = dtype
    params["device"] = offload_device
    params["model_options"] = model_options

    clip_obj.cond_stage_model = target.clip(**params)
    comfy.model_management.archive_model_dtypes(clip_obj.cond_stage_model)

    clip_obj.tokenizer = target.tokenizer(embedding_directory=embedding_directory, tokenizer_data=tokenizer_data)
    clip_obj.tokenizer_metadata = {
        k: v for k, v in tokenizer_data.items() if k.endswith("_tokenizer_json") and isinstance(v, str)
    }

    raw_slices: dict[str, DiskSlice] = {}
    if isinstance(state_dict, list):
        for c in state_dict:
            raw_slices.update(snapshot_disk_slices(c))
    elif isinstance(state_dict, dict):
        raw_slices.update(snapshot_disk_slices(state_dict))
    disk_slice_by_key = _index_clip_disk_slices(clip_obj.cond_stage_model, raw_slices)

    saved_mp_devices = _set_mixed_precision_device(clip_obj.cond_stage_model, None)
    try:
        if state_dict:
            if full_model or isinstance(state_dict, dict):
                m, u = clip_obj.cond_stage_model.load_state_dict(state_dict, strict=False, assign=True)
                if m:
                    m_filter = [a for a in m if ".logit_scale" not in a and ".transformer.text_projection.weight" not in a]
                    if m_filter:
                        logger.warning("[AppleSilicon-int8-Fast/streamer] clip missing: %s", m_filter[:10])
                if u:
                    logger.debug("[AppleSilicon-int8-Fast/streamer] clip unexpected (%d): %s", len(u), u[:10])
            else:
                clip_obj.cond_stage_model.can_assign_sd = True
                for mod in clip_obj.cond_stage_model.modules():
                    mod.can_assign_sd = True
                for c in state_dict:
                    m, u = clip_obj.cond_stage_model.load_sd(c)
                    if m:
                        logger.warning("[AppleSilicon-int8-Fast/streamer] clip missing (%d): %s", len(m), m[:10])
                    if u:
                        logger.debug("[AppleSilicon-int8-Fast/streamer] clip unexpected (%d): %s", len(u), u[:10])
    finally:
        _restore_mixed_precision_device(saved_mp_devices, fallback_device=offload_device)

    bindings = collect_disk_bindings(clip_obj.cond_stage_model, disk_slice_by_key, key_prefix="")
    file_pool = DirectFilePool(nocache=config.use_nocache)

    default_te_dtype = _pick_supported_compute_dtype(
        load_device,
        torch.bfloat16 if comfy.model_management.should_use_bf16(load_device) else torch.float16,
    )
    engine = StreamingEngine(
        model=clip_obj.cond_stage_model,
        bindings=bindings,
        file_pool=file_pool,
        config=config,
        default_compute_dtype=default_te_dtype,
    )
    clip_obj.patcher = StreamingModelPatcher(
        model=clip_obj.cond_stage_model,
        load_device=load_device,
        offload_device=offload_device,
        stream_engine=engine,
        stream_config=config,
    )
    clip_obj.patcher.set_model_compute_dtype(torch.float32)
    clip_obj.patcher.hook_mode = comfy.hooks.EnumHookMode.MinVram
    clip_obj.patcher.is_clip = True

    clip_obj.apply_hooks_to_conds = None
    clip_obj.layer_idx = None
    clip_obj.use_clip_schedule = False
    clip_obj.tokenizer_options = {}

    logger.info(
        "[AppleSilicon-int8-Fast/streamer] Indexed CLIP/text encoder %s: %.2f GB on SSD (%d bindings, %d stream groups, %d row-gather embeddings, target=%s)",
        clip_obj.cond_stage_model.__class__.__name__,
        engine.total_disk_bytes() / (1024 ** 3),
        len(bindings),
        len(engine.all_groups),
        len(engine.row_gather_embeddings),
        load_device,
    )
    return clip_obj


def _load_streaming_clip_patcher(
    ckpt_paths: list[str],
    clip_type: comfy.sd.CLIPType,
    device: str,
    config: StreamConfig,
    embedding_directory=None,
):
    clip = load_streaming_clip(
        ckpt_paths=ckpt_paths,
        clip_type=clip_type,
        device=device,
        config=config,
        embedding_directory=embedding_directory,
    )
    return clip.patcher


def load_streaming_clip(
    ckpt_paths: list[str],
    clip_type: comfy.sd.CLIPType = comfy.sd.CLIPType.STABLE_DIFFUSION,
    device: str = "auto",
    config: StreamConfig | None = None,
    embedding_directory=None,
) -> comfy.sd.CLIP:
    """Load one or more CLIP/text encoder safetensors files in SSD-streaming mode."""
    config = _with_role(config, "clip")
    if not all(is_safetensors_file(p) for p in ckpt_paths) or not is_int8_clip_paths(list(ckpt_paths)):
        kinds = [classify_safetensors_quant_path(p) if is_safetensors_file(p) else "non_safetensors" for p in ckpt_paths]
        logger.warning(
            "[AppleSilicon-int8-Fast/streamer] Non-INT8 text encoder detected (detected=%s); "
            "falling back to standard ComfyUI CLIP loader.",
            ", ".join(kinds),
        )
        with bypass_auto_hooks():
            return comfy.sd.load_clip(
                ckpt_paths=ckpt_paths,
                embedding_directory=embedding_directory,
                clip_type=clip_type,
            )

    clip_data: list[dict[str, torch.Tensor]] = []
    tokenizer_data: dict[str, object] = {}
    init_pool = DirectFilePool(nocache=config.use_nocache)
    try:
        for path in ckpt_paths:
            sd, metadata, _ = load_meta_state_dict(
                path,
                file_pool=init_pool,
                small_tensor_max_bytes=config.small_tensor_max_bytes,
            )
            sd, metadata = comfy.utils.convert_old_quants(sd, model_prefix="", metadata=metadata)
            for k, v in (metadata or {}).items():
                if k.endswith("_tokenizer_json"):
                    if k in tokenizer_data and tokenizer_data[k] != v:
                        raise ValueError(f"Conflicting embedded tokenizer: {k}")
                    tokenizer_data[k] = v
            clip_data.append(sd)
    finally:
        init_pool.close()

    captured: dict[str, object] = {}

    def _capture_clip(
        target=None,
        embedding_directory=None,
        no_init=False,
        tokenizer_data={},
        parameters=0,
        state_dict=[],
        model_options={},
        disable_dynamic=False,
    ):
        captured["target"] = target
        captured["embedding_directory"] = embedding_directory
        captured["tokenizer_data"] = tokenizer_data
        captured["parameters"] = parameters
        captured["state_dict"] = state_dict
        captured["model_options"] = model_options
        return captured

    with _CLIP_INTERCEPT_LOCK:
        orig_clip_cls = comfy.sd.CLIP
        comfy.sd.CLIP = _capture_clip
        try:
            comfy.sd.load_text_encoder_state_dicts(
                clip_data,
                embedding_directory=embedding_directory,
                clip_type=clip_type,
                model_options={},
                disable_dynamic=True,
                tokenizer_data=tokenizer_data,
            )
        finally:
            comfy.sd.CLIP = orig_clip_cls

    load_device = resolve_target_device(device)
    clip_obj = _build_streaming_clip(
        target=captured["target"],
        load_device=load_device,
        config=config,
        embedding_directory=captured["embedding_directory"],
        tokenizer_data=captured["tokenizer_data"],
        parameters=captured["parameters"],
        state_dict=captured["state_dict"],
        model_options=captured["model_options"],
        full_model=False,
    )
    clip_obj.patcher.cached_patcher_init = (
        _load_streaming_clip_patcher,
        (list(ckpt_paths), clip_type, device, config, embedding_directory),
    )
    return clip_obj


def _materialize_meta_dict(
    sd: dict[str, torch.Tensor],
    file_pool: DirectFilePool,
) -> dict[str, torch.Tensor]:
    """Read only the meta tensors present in *sd* from SSD into CPU RAM (used for VAE)."""
    out: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if torch.is_tensor(v) and v.is_meta:
            ds = getattr(v.untyped_storage(), "_apple_ssd_slice", None)
            if ds is not None:
                out[k] = file_pool.read_tensor(ds)
            else:
                out[k] = torch.zeros(v.shape, dtype=v.dtype, device="cpu")
        else:
            out[k] = v
    return out


def _load_streaming_checkpoint_clip_patcher(ckpt_path, compute_dtype, device, config, embedding_directory):
    _, clip, _, _ = load_streaming_checkpoint_full(
        ckpt_path=ckpt_path,
        output_vae=False,
        output_clip=True,
        output_clipvision=False,
        output_model=False,
        compute_dtype=compute_dtype,
        device=device,
        config=config,
        clip_config=config,
        embedding_directory=embedding_directory,
    )
    return clip.patcher


def _load_streaming_checkpoint_vae_patcher(ckpt_path, compute_dtype, device, config, embedding_directory):
    _, _, vae, _ = load_streaming_checkpoint_full(
        ckpt_path=ckpt_path,
        output_vae=True,
        output_clip=False,
        output_clipvision=False,
        output_model=False,
        compute_dtype=compute_dtype,
        device=device,
        config=config,
        embedding_directory=embedding_directory,
    )
    return vae.patcher


def load_streaming_checkpoint_full(
    ckpt_path: str,
    output_vae: bool = True,
    output_clip: bool = True,
    output_clipvision: bool = False,
    output_model: bool = True,
    compute_dtype: str = "auto",
    device: str = "auto",
    config: StreamConfig | None = None,
    clip_config: StreamConfig | None = None,
    embedding_directory=None,
) -> tuple[StreamingModelPatcher | None, comfy.sd.CLIP | None, comfy.sd.VAE | None, object | None]:
    """Load a bundled checkpoint safetensors file, returning ComfyUI's 4-tuple (model, clip, vae, clipvision)."""
    config = _with_role(config, "diffusion")
    effective_clip_config = _with_role(clip_config or config, "clip")
    quant_kind = classify_safetensors_quant_path(ckpt_path) if is_safetensors_file(ckpt_path) else "non_safetensors"
    if quant_kind != "int8":
        logger.warning(
            "[AppleSilicon-int8-Fast/streamer] '%s' is not an INT8 (int8_tensorwise) checkpoint "
            "(detected=%s); falling back to standard ComfyUI checkpoint loader.",
            ckpt_path,
            quant_kind,
        )
        with bypass_auto_hooks():
            return comfy.sd.load_checkpoint_guess_config(
                ckpt_path,
                output_vae=output_vae,
                output_clip=output_clip,
                output_clipvision=output_clipvision,
                embedding_directory=embedding_directory,
                output_model=output_model,
            )

    init_pool = DirectFilePool(nocache=config.use_nocache)
    try:
        sd, metadata, _ = load_meta_state_dict(
            ckpt_path,
            file_pool=init_pool,
            small_tensor_max_bytes=config.small_tensor_max_bytes,
        )
        sd = comfy.checkpoint_convert.convert_checkpoint(sd)

        diffusion_model_prefix = comfy.model_detection.unet_prefix_from_state_dict(sd)
        parameters = comfy.utils.calculate_parameters(sd, diffusion_model_prefix)
        weight_dtype = comfy.utils.weight_dtype(sd, diffusion_model_prefix)
        sd, metadata = comfy.utils.convert_old_quants(sd, diffusion_model_prefix, metadata=metadata)

        model_config = comfy.model_detection.model_config_from_unet(sd, diffusion_model_prefix, metadata=metadata)
        if model_config is None:
            logger.warning(
                "[AppleSilicon-int8-Fast/streamer] '%s' is not a bundled checkpoint; trying diffusion-only streaming loader.",
                ckpt_path,
            )
            diffusion_model = load_streaming_diffusion_model(
                ckpt_path,
                compute_dtype=compute_dtype,
                device=device,
                config=config,
            )
            return diffusion_model, None, comfy.sd.VAE(sd={}), None

        load_device = resolve_target_device(device)

        clipvision = None
        if output_clipvision and model_config.clip_vision_prefix is not None:
            cv_prefix = model_config.clip_vision_prefix
            cv_meta = {k: v for k, v in sd.items() if k.startswith(cv_prefix)}
            cv_sd = _materialize_meta_dict(cv_meta, init_pool)
            clipvision = comfy.clip_vision.load_clipvision_from_sd(cv_sd, cv_prefix, True)

        model_patcher = None
        if output_model:
            model_patcher = _build_streaming_diffusion_patcher(
                sd=sd,
                metadata=metadata,
                model_config=model_config,
                diffusion_model_prefix=diffusion_model_prefix,
                parameters=parameters,
                weight_dtype=weight_dtype,
                compute_dtype=compute_dtype,
                device=device,
                config=config,
            )
            model_patcher.cached_patcher_init = (
                load_streaming_checkpoint_full,
                (ckpt_path, False, False, False, True, compute_dtype, device, config, effective_clip_config, embedding_directory),
                0,
            )

        vae = None
        if output_vae:
            vae_meta = comfy.utils.state_dict_prefix_replace(
                sd, {k: "" for k in model_config.vae_key_prefix}, filter_keys=True
            )
            vae_sd = _materialize_meta_dict(vae_meta, init_pool)
            vae_sd = model_config.process_vae_state_dict(vae_sd)
            vae = comfy.sd.VAE(sd=vae_sd, metadata=metadata, device=load_device)
            if getattr(vae, "patcher", None) is not None:
                vae.patcher.cached_patcher_init = (
                    _load_streaming_checkpoint_vae_patcher,
                    (ckpt_path, compute_dtype, device, config, embedding_directory),
                )

        clip = None
        if output_clip:
            scaled_fp8_list = [k[:-len("scaled_fp8")] for k in list(sd.keys()) if k.endswith(".scaled_fp8")]
            if scaled_fp8_list:
                out_sd = {k: v for k, v in sd.items() if not any(k.startswith(pref) for pref in scaled_fp8_list)}
                for pref in scaled_fp8_list:
                    quant_sd, _ = comfy.utils.convert_old_quants(sd, pref, metadata={})
                    out_sd.update(quant_sd)
                sd = out_sd

            clip_target = model_config.clip_target(state_dict=sd)
            if clip_target is not None:
                clip_sd = model_config.process_clip_state_dict(sd)
                if len(clip_sd) > 0:
                    clip_params = comfy.utils.calculate_parameters(clip_sd)
                    tok_data = {
                        **clip_sd,
                        **{k: v for k, v in (metadata or {}).items() if k.endswith("_tokenizer_json")},
                    }
                    clip = _build_streaming_clip(
                        target=clip_target,
                        load_device=load_device,
                        config=effective_clip_config,
                        embedding_directory=embedding_directory,
                        tokenizer_data=tok_data,
                        parameters=clip_params,
                        state_dict=clip_sd,
                        model_options={},
                        full_model=True,
                    )
                    clip.patcher.cached_patcher_init = (
                        _load_streaming_checkpoint_clip_patcher,
                        (ckpt_path, compute_dtype, device, effective_clip_config, embedding_directory),
                    )
                else:
                    logger.warning("[AppleSilicon-int8-Fast/streamer] No CLIP/text encoder weights found in '%s'.", ckpt_path)

        return model_patcher, clip, vae, clipvision
    finally:
        init_pool.close()


def load_streaming_checkpoint(
    ckpt_path: str,
    output_vae: bool = True,
    output_clip: bool = True,
    output_model: bool = True,
    compute_dtype: str = "auto",
    device: str = "auto",
    config: StreamConfig | None = None,
    embedding_directory=None,
) -> tuple[StreamingModelPatcher | None, comfy.sd.CLIP | None, comfy.sd.VAE | None]:
    """Load a bundled checkpoint safetensors file with SSD streaming for both MODEL and CLIP."""
    model_patcher, clip, vae, _ = load_streaming_checkpoint_full(
        ckpt_path=ckpt_path,
        output_vae=output_vae,
        output_clip=output_clip,
        output_clipvision=False,
        output_model=output_model,
        compute_dtype=compute_dtype,
        device=device,
        config=config,
        embedding_directory=embedding_directory,
    )
    return model_patcher, clip, vae
