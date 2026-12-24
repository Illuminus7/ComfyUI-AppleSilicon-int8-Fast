This custom node is based on the original work of Paweł Mazurkiewicz ([ComfyUI-AppleSilicon-FP8](https://github.com/pawel-mazurkiewicz/ComfyUI-AppleSilicon-FP8)).

A lot of speed-up ideas were taken from the amazing work of Liu Liu on Draw Things. Open source repos:
- [draw-things-community](https://github.com/drawthingsai/draw-things-community) (Draw Things CLI)
- [ccv](https://github.com/liuliu/ccv)
- [s4nnc](https://github.com/liuliu/s4nnc)

Proudly vibe-coded using Claude.

# ComfyUI-AppleSilicon-int8-Fast

Fast int8 support in ComfyUI on Apple Silicon.

Copy this folder into `ComfyUI/custom_nodes/` and restart ComfyUI.

Alternative: Open the terminal, cd to your custom nodes folder, type git clone https://github.com/Illuminus7/ComfyUI-AppleSilicon-int8-Fast

The kernels are tuned on an M5 Max. Smaller M5 chips run the same kernels with fewer GPU cores; they should get the same relative speedups, but the large models (MiniMax H3 needs about 40 GB) won't fit in their memory.

This was tested with ComfyUI v0.43 to v0.50 and PyTorch 2.13 to 2.15. Future updates may break compatibility. Some speedups replace ComfyUI functions with fused versions of the same code; if a ComfyUI update changes one of them, the console says so at startup. Set `ASFP8_UPSTREAM_STRICT=1` to use ComfyUI's own code for those until the node is updated.

No startup arguments are needed (Comfy Desktop's default `--enable-manager` is fine). Memory-related arguments are not recommended.

The node pack adds **Load LoRA (Bypass, Optional)** (ComfyUI's bypass LoRA loader with `None` as the first choice, so a workflow can keep a LoRA slot and still run without a LoRA) and three optional **Apple Silicon SSD Stream** loader nodes under `loaders/apple_silicon` for per-workflow streaming overrides.

Sample workflows for Krea 2, MiniMax H3 and LTX 2.5 are on Hugging Face: [Illuminus7/Comfy_Int8_Fast_Workflows](https://huggingface.co/Illuminus7/Comfy_Int8_Fast_Workflows/tree/main). Using the exact models in the workflows is recommended. Put each file in the listed folder under `ComfyUI/models/`. The image-to-video workflows need a start image of your own in the Load Image node.

**SSD model streaming (new in 2.0).** On every Apple Silicon Mac, **INT8 (`int8_tensorwise`)** `.safetensors` models that are large for the Mac's RAM (such as MiniMax H3's 21 GB DiT + 15.7 GB Qwen3-VL-32B, or LTX 2.5's 21.5 GB DiT + 15.4 GB Gemma 4 12B on a 48 GB Mac) automatically stream directly from SSD via `F_NOCACHE` `pread(2)` and fixed MPS ping-pong buffers without changing workflow nodes. Streaming runs **only on the INT8 path** — FP8, NVFP4, INT4, and unquantized BF16/FP16 models always stay on ComfyUI's standard path, as do smaller INT8 models (such as Krea 2 at 12.9 GB on a 48 GB Mac). The size that counts as large scales with RAM: about 30% of RAM for a diffusion model (with its LoRAs) and for a text encoder, so on a 64 GB Mac MiniMax H3's and LTX 2.5's DiTs load through the streamer but stay fully in memory when they fit, and from 96 GB up these models all stay on ComfyUI's standard loader (on a 128 GB Mac, only an INT8 model of about 39 GB or more leaves it). Both the streaming threshold and how much RAM to use vs. leave free are calculated automatically from **model + attached LoRA size**, total system RAM and the RAM free at load time, while keeping `int8-Fast`'s W8A8 Metal kernels and fused model shaders active (including when standard or bypass LoRAs are used). Before a streamed model loads, other models are unloaded only if the streamed model would not otherwise fit. `AS_STREAM_MAX_RAM_GB=48` limits it to Macs with at most that much RAM (the default before this version); `AS_STREAM_THRESHOLD_GB`, `AS_STREAM_CLIP_THRESHOLD_GB`, `AS_STREAM_RESIDENT_GB`, and `AS_STREAM_MIN_FREE_GB` override the defaults.

To turn auto-streaming off, use either of these:
- the environment variable `AS_STREAM_ENABLE=0`: from the terminal, `AS_STREAM_ENABLE=0 python main.py`; for ComfyUI Desktop, run `launchctl setenv AS_STREAM_ENABLE 0` in the terminal, then restart ComfyUI (`launchctl unsetenv AS_STREAM_ENABLE` turns it back on)
- a `config.json` file in this node's folder containing `{"enable": false}`. This works however ComfyUI is started, including by another app; delete the file to turn streaming back on.

If both are set, the environment variable wins. The **Apple Silicon SSD Stream** loader nodes still stream the models loaded through them.

**Fast INT8 ConvRot LoRA merging.** Applying standard (non-bypass) LoRAs to INT8 ConvRot models (such as Krea 2, MiniMax H3, or LTX 2.5) merges directly in rotated ConvRot space via a single-pass Metal shader — rotating only the tiny low-rank LoRA `down` matrix instead of un-rotating and re-rotating all model weights, and using in-register FWHT Metal kernels for non-plain adapters (`ASFP8_INT8_LORA_MERGE=off` disables).

**INT8 attention** is on by default. It makes generation faster (about 6% for Krea 2 at 2048×2048 and 9–12% for MiniMax H3 video), but it may change images slightly: same scene and composition, with small differences in details. Layers that a model's checkpoint marks for full-precision attention keep it (Ideogram 4.6 marks 7 of its 34). To turn it off, start ComfyUI with the environment variable `INT8_ATTENTION=off`:
- from the terminal: `INT8_ATTENTION=off python main.py`
- ComfyUI Desktop: run `launchctl setenv INT8_ATTENTION off` in the terminal, then restart ComfyUI (`launchctl unsetenv INT8_ATTENTION` turns it back on).

**Large images decode.** Without this node, decoding an image of about 3 megapixels or more (such as 2048×2048) with a Flux-style VAE, including the Flux 2 VAE used by Ideogram 4 and 4.6, can fail with "MPSGraph does not support tensor dims larger than INT_MAX". The VAE's attention now runs in slices that stay under that limit, with the same results. To turn this off, set `ASFP8_VAE_SLICE_ATTN=off` the same way.

**Faster model loading** is on by default. When memory is tight, large models load without briefly taking twice their size in memory, which avoids swapping (on a 48 GB Mac, the first MiniMax H3 image takes about 30 seconds instead of 2 minutes). To turn it off, set `APPLESILICON_MMAP_LOAD=off` the same way. Switching between workflows (for example from MiniMax H3 video to H3 image) also frees the previous model's memory before the next one loads. When a video needs the memory, a large text encoder (such as MiniMax H3's) is also unloaded before sampling, which reduces swapping. To keep it loaded, set `APPLESILICON_TE_OFFLOAD=off`. When an app asks ComfyUI to free its memory (`/free`), the models are dropped right away instead of first being copied back to RAM, which could take minutes on a Mac that was short of memory; `APPLESILICON_FAST_FREE=off` turns this off.

**Prompt expansion on MLX.** When `mlx-lm` or `mlx-vlm` is installed, the TextGenerate step for a Qwen3-VL 4B text encoder (Krea 2) or a Gemma 3 12B one (LTX 2) runs on MLX, which is much faster than PyTorch for token-by-token generation. It does not use the text encoder file you loaded: it uses a separate 4-bit MLX model that is downloaded from Hugging Face the first time (`mlx-community/Qwen3-VL-4B-Instruct-4bit`, and for Gemma `mlx-community/gemma-3-12b-it-qat-abliterated-lm-4bit`, an abliterated build matching the encoder LTX 2 usually ships with). So the expanded prompt can differ from what the loaded encoder would write. Choose other MLX models with `ASFP8_MLX_QWEN3VL_REPO` / `ASFP8_MLX_GEMMA3_REPO`, or turn it off with `ASFP8_DISABLE_MLX_TEXTGEN=1`. The MLX model stays loaded between runs and is released when models are unloaded (including `/free`) or when ComfyUI needs the memory for another model. Other encoders, such as LTX 2.5's Gemma 4, use ComfyUI's own generation.

Without MLX, prompt expansion is about twice as fast as before (on an M5 Max, 76 instead of 37 tokens per second) with a Qwen3-VL 4B text encoder whose vocabulary table is stored in INT8, such as [`qwen3vl_4b_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/Krea-2/resolve/main/text_encoders/qwen3vl_4b_int8_convrot.safetensors) (4.9 GB): each new token reads the INT8 vocabulary weights directly instead of first converting the whole table to BF16. The `qwen3vl_4b_int8.safetensors` listed under Krea 2 below stores that table in BF16, so this does not speed it up. With an INT8 table, the expanded prompt can differ slightly from what ComfyUI alone writes, because these scores are computed more precisely. To keep ComfyUI's own calculation, set `ASFP8_INT8_LOGITS=off` the same way as `INT8_ATTENTION` above.

### Krea 2

`krea2_turbo_t2i.json` needs [rgthree-comfy](https://github.com/rgthree/rgthree-comfy), installable from ComfyUI Manager. Its LoRA stack is empty by default.

| File | Folder | Size | Download |
|---|---|---|---|
| `Krea2_Turbo_convrot_int8mixed.safetensors` | `diffusion_models` | 12.9 GB | [Winnougan/Krea-2-Base-Turbo-NVFP4-FP8-INT8](https://huggingface.co/Winnougan/Krea-2-Base-Turbo-NVFP4-FP8-INT8/resolve/main/Krea2_Turbo_convrot_int8mixed.safetensors) |
| `qwen3vl_4b_int8.safetensors` | `text_encoders` | 4.8 GB | [Winnougan/Krea-2-Base-Turbo-NVFP4-FP8-INT8](https://huggingface.co/Winnougan/Krea-2-Base-Turbo-NVFP4-FP8-INT8/resolve/main/Text%20Encoder/qwen3vl_4b_int8.safetensors) |
| `wan_2.1_vae.safetensors` | `vae` | 0.25 GB | [Comfy-Org/Wan_2.1_ComfyUI_repackaged](https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/vae/wan_2.1_vae.safetensors) |

### MiniMax H3

`minimax_h3_t2v_mac.json` (text-to-video) and `minimax_h3_i2v_mac.json` (image-to-video) share the models and the turbo LoRA. MiniMax H3 needs about 40 GB of memory.

| File | Folder | Size | Download |
|---|---|---|---|
| `minimax_h3_fl2va_pruned_int8_convrot.safetensors` | `diffusion_models` | 21.0 GB | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors) |
| `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | `text_encoders` | 15.7 GB | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors) |
| `minimax_h3_video_vae_int8_convrot.safetensors` | `vae` | 2.8 GB | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_int8_convrot.safetensors) |
| `minimax_h3_audio_vae_fp32.safetensors` | `vae` | 0.6 GB | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_audio_vae_fp32.safetensors) |
| `minimax_h3_turbo_v4_step600_pruned_comfyui.safetensors` (turbo LoRA) | `loras` | 0.6 GB | [drbaph/MiniMax-H3-Turbo-Lora-ComfyUI](https://huggingface.co/drbaph/MiniMax-H3-Turbo-Lora-ComfyUI/resolve/main/minimax_h3_turbo_v4_step600_pruned_comfyui.safetensors) |

### LTX 2.5

`ltx2_5_t2v_mac.json` (text-to-video) and `ltx2_5_i2v_mac.json` (image-to-video) share the models. Their optional LoRA slot is set to None: pick a LoRA and its strength on the main node to use one. The Lightricks repo is gated: accept its license on Hugging Face before downloading.

| File | Folder | Size | Download |
|---|---|---|---|
| `ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors` | `diffusion_models` | 21.5 GB | [Lightricks/LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5/resolve/main/diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors) |
| `gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors` | `text_encoders` | 15.4 GB | [Lightricks/LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5/resolve/main/text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors) |
| `gemma4_e2b_it_int8_convrot.safetensors` (prompt enhancer; the workflows won't queue without it, even with it off) | `text_encoders` | 5.2 GB | [Comfy-Org/gemma-4](https://huggingface.co/Comfy-Org/gemma-4/resolve/main/text_encoders/gemma4_e2b_it_int8_convrot.safetensors) |
| `ltx-2.5-video-vae-bf16.safetensors` | `vae` | 1.5 GB | [Lightricks/LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5/resolve/main/vae/ltx-2.5-video-vae-bf16.safetensors) |
| `ltx-2.5-audio-vae-bf16.safetensors` | `vae` | 0.4 GB | [Lightricks/LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5/resolve/main/vae/ltx-2.5-audio-vae-bf16.safetensors) |
| `ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors` | `latent_upscale_models` | 1.0 GB | [Lightricks/LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5/resolve/main/latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors) |

## Running the tests

The tests find ComfyUI three folders up, so run them from this folder inside `ComfyUI/custom_nodes/`, with ComfyUI's own Python. pytest isn't part of ComfyUI, so install it there first:

```bash
python -m pip install pytest
python -m pytest tests
```

Most tests need an Apple Silicon GPU and skip without one. `tests/` is left out of the published package.

After a ComfyUI release, `python tests/upstream_fingerprints.py /path/to/ComfyUI v0.47.1` lists which replaced functions changed; `tests/test_upstream.py` fails until they are reviewed.

## License

MIT; see [LICENSE](LICENSE).
