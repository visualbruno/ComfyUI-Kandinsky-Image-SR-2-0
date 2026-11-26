import json
import logging
import math
import os

import torch
import torch.nn.functional as F

import comfy.model_management as mm
import comfy.model_patcher
import comfy.ops
import comfy.utils
import folder_paths

from .kandinsky_sr.model import DEFAULT_CONFIG, KandinskySRTransformer, bake_modulation

HF_REPO = "visualbruno/Kandinsky-ImageSR-2.0"
MODEL_FILES = ["kandinsky_image_sr_2.0_fp8.safetensors", "kandinsky_image_sr_2.0_bf16.safetensors"]
# Safetensors header entries holding the transformer config (export script, hand-merged files).
CONFIG_KEYS = ("kandinsky_image_sr_config", "transformer_config")
# FLUX.1 VAE scaling. The model was trained on `latent * scaling_factor`, without the shift.
VAE_SCALING_FACTOR = 0.3611
# Calibrated creativity levels 0..8 per upscale factor; level 4 is the default strength.
CREATIVITY_TIMESTEPS = {
    2: (0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30),
    4: (0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38),
}
# Transformer activation peak: ~66 KiB per image token plus one dequantized weight (measured),
# with headroom.
BYTES_PER_TOKEN = 80 * 1024
ACTIVATION_BASE = 128 * 1024 * 1024
# Tiles per VAE call; ComfyUI splits each call further to fit the free VRAM.
VAE_CHUNK = 8

log = logging.getLogger("KandinskyImageSR")


def model_choices():
    local = [
        name
        for name in folder_paths.get_filename_list("diffusion_models")
        if "kandinsky_image_sr" in os.path.basename(name).lower()
    ]
    return MODEL_FILES + sorted(set(local) - set(MODEL_FILES))


def resolve_model_path(name):
    path = folder_paths.get_full_path("diffusion_models", name)
    if path is not None:
        return path
    if name not in MODEL_FILES:
        raise FileNotFoundError(f"{name} not found in the diffusion_models folder")
    from huggingface_hub import hf_hub_download

    target = folder_paths.get_folder_paths("diffusion_models")[0]
    log.info("Downloading %s from %s to %s", name, HF_REPO, target)
    return hf_hub_download(repo_id=HF_REPO, filename=name, local_dir=target)


def load_transformer(path):
    sd, metadata = comfy.utils.load_torch_file(path, safe_load=True, return_metadata=True)
    config = dict(DEFAULT_CONFIG)
    for key in CONFIG_KEYS:
        if metadata and key in metadata:
            config.update(json.loads(metadata[key]))
            break

    load_device = mm.get_torch_device()
    offload_device = mm.unet_offload_device()
    compute_dtype = torch.bfloat16 if mm.should_use_bf16(load_device) else torch.float32
    if any(key.endswith("modulation.out_layer.weight") for key in sd):
        sd = bake_modulation(dict(sd), load_device)

    weight_dtype = sd["visual_embeddings.in_layer.weight"].dtype
    quantized = comfy.utils.detect_layer_quantization(sd, "") is not None
    if quantized:
        disabled = comfy.ops.get_disabled_quant_formats(load_device)
        operations = comfy.ops.mixed_precision_ops({}, compute_dtype, disabled=disabled)
    else:
        operations = comfy.ops.pick_operations(weight_dtype, compute_dtype, load_device)

    model = KandinskySRTransformer(config, dtype=weight_dtype, device=offload_device, operations=operations)
    model.compute_dtype = compute_dtype
    model.manual_cast_dtype = compute_dtype if quantized or weight_dtype != compute_dtype else None
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"Not a Kandinsky ImageSR 2.0 transformer: missing {missing[:5]}, unexpected {unexpected[:5]}")
    model.eval()
    log.info("Loaded %s (%s weights, %s compute)", os.path.basename(path), "fp8" if quantized else weight_dtype, compute_dtype)
    return comfy.model_patcher.ModelPatcher(model, load_device=load_device, offload_device=offload_device)


def tile_positions(length, tile, stride):
    if length <= tile:
        return [0]
    positions = list(range(0, length - tile, stride))
    if positions[-1] + tile < length:
        positions.append(length - tile)
    return positions


def blend_window(size, top, bottom, left, right):
    """Hanning window that stays flat towards the image borders."""
    ramp = 0.5 - 0.5 * torch.cos(2 * math.pi * torch.arange(size) / size)
    wy, wx = ramp.clone(), ramp.clone()
    half = size // 2
    if top:
        wy[:half] = 1.0
    if bottom:
        wy[half:] = 1.0
    if left:
        wx[:half] = 1.0
    if right:
        wx[half:] = 1.0
    return wy[:, None] * wx[None, :]


class KandinskyImageSRModelLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_name": (model_choices(), {
                    "tooltip": f"Transformer weights from models/diffusion_models. Missing files are downloaded from {HF_REPO}.",
                }),
            }
        }

    RETURN_TYPES = ("KANDINSKY_SR_MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load"
    CATEGORY = "Kandinsky Image SR"
    DESCRIPTION = "Loads the Kandinsky ImageSR 2.0 transformer. Use it with the FLUX.1 VAE (ae.safetensors)."

    def load(self, model_name):
        return (load_transformer(resolve_model_path(model_name)),)


class KandinskyImageSRUpscale:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("KANDINSKY_SR_MODEL",),
                "vae": ("VAE", {"tooltip": "The FLUX.1 VAE (ae.safetensors or flux1_vae_bf16.safetensors)."}),
                "image": ("IMAGE",),
                "upscale_factor": (["x2", "x4"], {"default": "x4"}),
                "creativity": ("INT", {
                    "default": 4, "min": 0, "max": 8,
                    "tooltip": "Calibrated strength. 4 is the default; lower keeps closer to the input, higher invents more detail.",
                }),
                "tile_size": ("INT", {
                    "default": 1024, "min": 512, "max": 1024, "step": 64,
                    "tooltip": "Output tile size in pixels. The model was trained on 1024; smaller tiles use less VRAM.",
                }),
                "overlap": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 0.75, "step": 0.05,
                                      "tooltip": "Overlap between neighbouring tiles."}),
                "tile_batch_size": ("INT", {"default": 1, "min": 1, "max": 16,
                                            "tooltip": "Tiles run through the transformer together."}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "upscale"
    CATEGORY = "Kandinsky Image SR"
    DESCRIPTION = "One-step super-resolution with Kandinsky ImageSR 2.0, processed in blended tiles."

    def upscale(self, model, vae, image, upscale_factor, creativity, tile_size, overlap, tile_batch_size):
        factor = int(upscale_factor[1:])
        t = CREATIVITY_TIMESTEPS[factor][creativity]
        lq_tile = tile_size // factor
        stride = max(1, int(lq_tile * (1.0 - overlap)))

        outputs = []
        for pixels in image:
            lq = pixels.movedim(-1, 0)[None, :3].float()
            height, width = lq.shape[-2:]
            lq = F.pad(lq, (0, max(0, lq_tile - width), 0, max(0, lq_tile - height)), mode="replicate")
            tops = tile_positions(lq.shape[-2], lq_tile, stride)
            lefts = tile_positions(lq.shape[-1], lq_tile, stride)
            cells = [(row, col) for row in range(len(tops)) for col in range(len(lefts))]
            progress = comfy.utils.ProgressBar(3 * len(cells))

            # 1. Encode every tile, bicubic-upsampled to the output resolution.
            latents = []
            for start in range(0, len(cells), VAE_CHUNK):
                mm.throw_exception_if_processing_interrupted()
                tiles = []
                for row, col in cells[start:start + VAE_CHUNK]:
                    tile = lq[:, :, tops[row]:tops[row] + lq_tile, lefts[col]:lefts[col] + lq_tile]
                    tiles.append(F.interpolate(tile, size=(tile_size, tile_size), mode="bicubic", align_corners=False))
                encoded = vae.encode(torch.cat(tiles).clamp(0.0, 1.0).movedim(1, -1)).float().cpu()
                latents.extend((encoded * VAE_SCALING_FACTOR).split(1))
                progress.update(len(tiles))

            # 2. One flow step per tile: x0 = x_t - t * v.
            tokens = (tile_size // 16) ** 2 * tile_batch_size
            mm.load_models_gpu([model], memory_required=ACTIVATION_BASE + tokens * BYTES_PER_TOKEN)
            transformer = model.model
            corrected = []
            for start in range(0, len(latents), tile_batch_size):
                mm.throw_exception_if_processing_interrupted()
                batch = torch.cat(latents[start:start + tile_batch_size])
                with torch.no_grad():
                    velocity = transformer(batch.to(model.load_device), t).cpu()
                corrected.extend((batch - t * velocity).split(1))
                progress.update(batch.shape[0])

            # 3. Decode and blend the tiles with boundary-aware Hanning windows.
            out = torch.zeros(3, lq.shape[-2] * factor, lq.shape[-1] * factor)
            weight = torch.zeros(1, *out.shape[1:])
            for start in range(0, len(cells), VAE_CHUNK):
                mm.throw_exception_if_processing_interrupted()
                decoded = vae.decode(torch.cat(corrected[start:start + VAE_CHUNK]) / VAE_SCALING_FACTOR)
                for (row, col), pixels in zip(cells[start:start + VAE_CHUNK], decoded.float().cpu().movedim(-1, 1)):
                    window = blend_window(tile_size, row == 0, row == len(tops) - 1, col == 0, col == len(lefts) - 1)
                    top, left = tops[row] * factor, lefts[col] * factor
                    out[:, top:top + tile_size, left:left + tile_size] += pixels * window
                    weight[:, top:top + tile_size, left:left + tile_size] += window
                progress.update(decoded.shape[0])

            out = out / weight.clamp_min(1e-6)
            outputs.append(out[:, :height * factor, :width * factor].movedim(0, -1))
        return (torch.stack(outputs),)


NODE_CLASS_MAPPINGS = {
    "KandinskyImageSRModelLoader": KandinskyImageSRModelLoader,
    "KandinskyImageSRUpscale": KandinskyImageSRUpscale,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "KandinskyImageSRModelLoader": "Kandinsky Image SR Model Loader",
    "KandinskyImageSRUpscale": "Kandinsky Image SR Upscale",
}
