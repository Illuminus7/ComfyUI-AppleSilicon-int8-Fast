"""Optional explicit ComfyUI V3 nodes for Apple Silicon zero-swap SSD model streaming.

Registered into NODE_CLASS_MAPPINGS alongside Load LoRA (Bypass, Optional) so workflows
requiring per-node overrides (resident_cache_gb, min_free_ram_gb, compute_dtype) keep
working seamlessly.
"""

from __future__ import annotations

import comfy.sd
import folder_paths
from comfy_api.latest import io

if __package__:
    from ._patches.model_streamer.loaders import (
        load_streaming_checkpoint,
        load_streaming_clip,
        load_streaming_diffusion_model,
    )
    from ._patches.model_streamer.streamer import StreamConfig
else:
    from _patches.model_streamer.loaders import (
        load_streaming_checkpoint,
        load_streaming_clip,
        load_streaming_diffusion_model,
    )
    from _patches.model_streamer.streamer import StreamConfig

_NONE_OPTION = "(none)"
_CATEGORY = "loaders/apple_silicon"
_COMPUTE_DTYPES = ["auto", "bfloat16", "float16", "float32"]
_CLIP_DEVICES = ["auto", "mps", "cpu"]


def _clip_type_options() -> list[str]:
    return [t.name.lower() for t in comfy.sd.CLIPType]


def _streaming_inputs(default_resident_gb: float = -1.0) -> list[io.Input]:
    return [
        io.Float.Input(
            "resident_cache_gb",
            default=default_resident_gb,
            min=-1.0,
            max=256.0,
            step=0.5,
            tooltip=(
                "Unified RAM budget (GB) for pinning transformer blocks resident on MPS. "
                "-1.0 = Auto (computed from model + LoRA size and system RAM); "
                "0.0 = stream all blocks (lowest RAM); > 0 = explicit GB cap."
            ),
        ),
        io.Float.Input(
            "min_free_ram_gb",
            default=0.0,
            min=0.0,
            max=64.0,
            step=0.5,
            tooltip=(
                "Minimum free unified RAM (GB) reserved for macOS, activations, and Metal buffers. "
                "0.0 = Auto (scaled from model + LoRA size and total RAM); > 0 = explicit GB floor."
            ),
        ),
        io.Boolean.Input(
            "async_prefetch",
            default=True,
            tooltip="Overlap SSD reads (and CPU FP8/quant dequantization) of block N+1 with Metal GPU compute of block N.",
        ),
        io.Int.Input(
            "mps_buffer_slots",
            default=2,
            min=1,
            max=2,
            step=1,
            advanced=True,
            tooltip="Number of reusable MPS block buffers (2 = ping-pong overlap; 1 = lowest peak memory).",
        ),
        io.Int.Input(
            "io_threads",
            default=4,
            min=1,
            max=8,
            step=1,
            advanced=True,
            tooltip="Parallel pread(2) worker threads for saturating Apple Silicon NVMe bandwidth.",
        ),
        io.Boolean.Input(
            "use_nocache",
            default=True,
            advanced=True,
            tooltip="Enable macOS F_NOCACHE on model files so streaming reads bypass the Unified Buffer Cache and never trigger swap.",
        ),
        io.Boolean.Input(
            "unload_other_models",
            default=True,
            advanced=True,
            tooltip="Unload previously loaded models (e.g. CLIP before sampling, or DiT before VAE decode) before arming the stream.",
        ),
    ]


def _build_stream_config(
    resident_cache_gb: float,
    min_free_ram_gb: float,
    async_prefetch: bool,
    mps_buffer_slots: int,
    io_threads: int,
    use_nocache: bool,
    unload_other_models: bool,
    role: str = "diffusion",
) -> StreamConfig:
    res_gb = float(resident_cache_gb)
    mf_gb = float(min_free_ram_gb)
    return StreamConfig(
        resident_cache_gb=-1.0 if res_gb < 0 else res_gb,
        min_free_ram_gb=None if mf_gb <= 0.0 else max(0.5, mf_gb),
        async_prefetch=bool(async_prefetch),
        io_threads=max(1, min(8, int(io_threads))),
        mps_buffer_slots=max(1, min(2, int(mps_buffer_slots))),
        use_nocache=bool(use_nocache),
        unload_other_models=bool(unload_other_models),
        role=role,
    )


class AppleSiliconSSDModelLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="AppleSiliconSSDModelLoader",
            display_name="Load Diffusion Model (Apple Silicon SSD Stream)",
            category=_CATEGORY,
            description=(
                "Drop-in replacement for Load Diffusion Model that streams INT8 (int8_tensorwise) .safetensors "
                "models directly from SSD via F_NOCACHE pread(2) into fixed MPS ping-pong buffers, preventing "
                "swap thrashing and OOM on Apple Silicon (e.g. MiniMax H3 on a 48 GB Mac or smaller). Non-INT8 models "
                "(FP8, NVFP4, BF16, etc.) fall back automatically to ComfyUI's standard loader."
            ),
            inputs=[
                io.Combo.Input(
                    "unet_name",
                    options=folder_paths.get_filename_list("diffusion_models"),
                    tooltip="Diffusion model .safetensors file from models/diffusion_models.",
                ),
                io.Combo.Input(
                    "compute_dtype",
                    options=_COMPUTE_DTYPES,
                    default="auto",
                    tooltip="Compute precision on MPS. 'auto' keeps the checkpoint dtype (or casts FP8/quantized weights to BF16/FP16 on Apple Silicon).",
                ),
                *_streaming_inputs(),
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(
        cls,
        unet_name: str,
        compute_dtype: str,
        resident_cache_gb: float,
        min_free_ram_gb: float,
        async_prefetch: bool,
        mps_buffer_slots: int,
        io_threads: int,
        use_nocache: bool,
        unload_other_models: bool,
    ) -> io.NodeOutput:
        unet_path = folder_paths.get_full_path_or_raise("diffusion_models", unet_name)
        config = _build_stream_config(
            resident_cache_gb=resident_cache_gb,
            min_free_ram_gb=min_free_ram_gb,
            async_prefetch=async_prefetch,
            mps_buffer_slots=mps_buffer_slots,
            io_threads=io_threads,
            use_nocache=use_nocache,
            unload_other_models=unload_other_models,
            role="diffusion",
        )
        model = load_streaming_diffusion_model(
            unet_path=unet_path,
            compute_dtype=compute_dtype,
            device="auto",
            config=config,
        )
        return io.NodeOutput(model)


class AppleSiliconSSDCLIPLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        te_files = folder_paths.get_filename_list("text_encoders")
        clip_types = _clip_type_options()
        default_type = "stable_diffusion" if "stable_diffusion" in clip_types else clip_types[0]
        return io.Schema(
            node_id="AppleSiliconSSDCLIPLoader",
            display_name="Load CLIP (Apple Silicon SSD Stream)",
            category=_CATEGORY,
            description=(
                "Drop-in replacement for Load CLIP / Dual CLIP that streams large INT8 (int8_tensorwise) text encoders "
                "(such as MiniMax H3's Qwen3-VL-32B) directly from SSD on MPS using row-gathered embeddings and "
                "block-by-block streaming with zero swap. Non-INT8 encoders (FP8, BF16, etc.) fall back to ComfyUI's standard loader."
            ),
            inputs=[
                io.Combo.Input(
                    "clip_name",
                    options=te_files,
                    tooltip="Primary text encoder .safetensors file from models/text_encoders.",
                ),
                io.Combo.Input(
                    "type",
                    options=clip_types,
                    default=default_type,
                    tooltip="Text encoder architecture family (use 'minimax' for MiniMax H3 Qwen3-VL-32B).",
                ),
                io.Combo.Input(
                    "device",
                    options=_CLIP_DEVICES,
                    default="auto",
                    tooltip="Execution device ('auto' selects MPS on Apple Silicon for fast Metal execution while streaming).",
                ),
                *_streaming_inputs(default_resident_gb=0.0),
                io.Combo.Input(
                    "clip_name2",
                    options=[_NONE_OPTION, *te_files],
                    default=_NONE_OPTION,
                    optional=True,
                    advanced=True,
                    tooltip="Optional second text encoder file for dual-CLIP setups (e.g. Flux, SDXL, HunyuanVideo, LTXV).",
                ),
            ],
            outputs=[io.Clip.Output()],
        )

    @classmethod
    def execute(
        cls,
        clip_name: str,
        type: str,
        device: str,
        resident_cache_gb: float,
        min_free_ram_gb: float,
        async_prefetch: bool,
        mps_buffer_slots: int,
        io_threads: int,
        use_nocache: bool,
        unload_other_models: bool,
        clip_name2: str = _NONE_OPTION,
    ) -> io.NodeOutput:
        clip_type = getattr(comfy.sd.CLIPType, type.upper(), None)
        if clip_type is None:
            raise ValueError(f"Unknown CLIP type '{type}'.")

        ckpt_paths = [folder_paths.get_full_path_or_raise("text_encoders", clip_name)]
        if clip_name2 and clip_name2 != _NONE_OPTION:
            ckpt_paths.append(folder_paths.get_full_path_or_raise("text_encoders", clip_name2))

        config = _build_stream_config(
            resident_cache_gb=resident_cache_gb,
            min_free_ram_gb=min_free_ram_gb,
            async_prefetch=async_prefetch,
            mps_buffer_slots=mps_buffer_slots,
            io_threads=io_threads,
            use_nocache=use_nocache,
            unload_other_models=unload_other_models,
            role="clip",
        )
        clip = load_streaming_clip(
            ckpt_paths=ckpt_paths,
            clip_type=clip_type,
            device=device,
            config=config,
            embedding_directory=folder_paths.get_folder_paths("embeddings"),
        )
        return io.NodeOutput(clip)


class AppleSiliconSSDCheckpointLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="AppleSiliconSSDCheckpointLoader",
            display_name="Load Checkpoint (Apple Silicon SSD Stream)",
            category=_CATEGORY,
            description=(
                "Drop-in replacement for Load Checkpoint that streams INT8 (int8_tensorwise) bundled .safetensors "
                "checkpoints directly from SSD while loading only the VAE into memory. Non-INT8 checkpoints "
                "(FP8, NVFP4, BF16, etc.) fall back automatically to ComfyUI's standard loader."
            ),
            inputs=[
                io.Combo.Input(
                    "ckpt_name",
                    options=folder_paths.get_filename_list("checkpoints"),
                    tooltip="Bundled checkpoint .safetensors file from models/checkpoints.",
                ),
                io.Combo.Input(
                    "compute_dtype",
                    options=_COMPUTE_DTYPES,
                    default="auto",
                    tooltip="Compute precision on MPS.",
                ),
                *_streaming_inputs(),
            ],
            outputs=[
                io.Model.Output(),
                io.Clip.Output(),
                io.Vae.Output(),
            ],
        )

    @classmethod
    def execute(
        cls,
        ckpt_name: str,
        compute_dtype: str,
        resident_cache_gb: float,
        min_free_ram_gb: float,
        async_prefetch: bool,
        mps_buffer_slots: int,
        io_threads: int,
        use_nocache: bool,
        unload_other_models: bool,
    ) -> io.NodeOutput:
        ckpt_path = folder_paths.get_full_path_or_raise("checkpoints", ckpt_name)
        config = _build_stream_config(
            resident_cache_gb=resident_cache_gb,
            min_free_ram_gb=min_free_ram_gb,
            async_prefetch=async_prefetch,
            mps_buffer_slots=mps_buffer_slots,
            io_threads=io_threads,
            use_nocache=use_nocache,
            unload_other_models=unload_other_models,
            role="diffusion",
        )
        model, clip, vae = load_streaming_checkpoint(
            ckpt_path=ckpt_path,
            output_vae=True,
            output_clip=True,
            output_model=True,
            compute_dtype=compute_dtype,
            device="auto",
            config=config,
            embedding_directory=folder_paths.get_folder_paths("embeddings"),
        )
        return io.NodeOutput(model, clip, vae)


STREAMER_NODE_LIST = [
    AppleSiliconSSDModelLoader,
    AppleSiliconSSDCLIPLoader,
    AppleSiliconSSDCheckpointLoader,
]

NODE_CLASS_MAPPINGS = {
    "AppleSiliconSSDModelLoader": AppleSiliconSSDModelLoader,
    "AppleSiliconSSDCLIPLoader": AppleSiliconSSDCLIPLoader,
    "AppleSiliconSSDCheckpointLoader": AppleSiliconSSDCheckpointLoader,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AppleSiliconSSDModelLoader": "Load Diffusion Model (Apple Silicon SSD Stream)",
    "AppleSiliconSSDCLIPLoader": "Load CLIP (Apple Silicon SSD Stream)",
    "AppleSiliconSSDCheckpointLoader": "Load Checkpoint (Apple Silicon SSD Stream)",
}
