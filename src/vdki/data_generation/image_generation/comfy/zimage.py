"""Z-Image-Turbo with ControlNet for structural guidance."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from ..config import GenerationSettings
from .client import ComfyClient, Workflow

ZIMAGE_DEFAULTS: GenerationSettings = {
    "unet": "z_image_turbo_int8_convrot.safetensors",
    "clip": "qwen_3_4b_fp8_mixed.safetensors",
    "vae": "ae.safetensors",
    "controlnet": "Z-Image-Turbo-Fun-Controlnet-Union-2.1-2602-8steps.safetensors",
    "steps": 8,
    "strength": 0.85,  # control_context_scale; the model card recommends 0.65-1.0
    "denoise": 1.0,  # < 1: img2img from `init` (keeps the robot's colours, the prompt alone may not)
}


MIN_DEPTH_M = 1e-4


def canny_control(rgb: Image.Image, keep: NDArray[np.bool_], low: int = 60, high: int = 160) -> Image.Image:
    """Edges of robot and mount only (no floor grid, no horizon): white lines on black, as the ControlNet expects."""
    import cv2

    gray = cv2.cvtColor(np.asarray(rgb.convert("RGB")), cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, low, high)
    outline = cv2.Canny(keep.astype(np.uint8) * 255, 50, 150)  # silhouette even where contrast is low
    edges = np.maximum(edges, outline)
    region = cv2.dilate(keep.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    edges[~region] = 0
    return Image.fromarray(edges).convert("RGB")


def depth_control(depth: NDArray[np.float32], keep: NDArray[np.bool_]) -> Image.Image:
    """Inverse-depth (disparity) map of robot and mount only (near = bright 255, far = dark, background = 0).
    Matches DepthAnything / MiDaS convention expected by Z-Image-Turbo-Fun-Controlnet-Union-2.1 without forcing
    a flat empty floor plane into the generated hall."""
    inv = np.zeros_like(depth, dtype=np.float32)
    valid = keep & np.isfinite(depth) & (depth > MIN_DEPTH_M)
    if valid.any():
        d = 1.0 / depth[valid]
        lo, hi = float(np.percentile(d, 1)), float(np.percentile(d, 99))
        norm = np.clip((d - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        inv[valid] = 0.35 + 0.65 * norm
    u8 = np.clip(inv * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(u8).convert("RGB")


@dataclass(frozen=True)
class ControlInputs[T]:
    init: T | None = None
    inpaint_image: T | None = None
    inpaint_mask: T | None = None
    denoise_map: T | None = None


def zimage_control_workflow(
    control: str, prompt: str, seed: int, size: tuple[int, int], cfg: GenerationSettings, inputs: ControlInputs[str]
) -> Workflow:
    width, height = size
    init, inpaint_image, inpaint_mask, denoise_map = (
        inputs.init,
        inputs.inpaint_image,
        inputs.inpaint_mask,
        inputs.denoise_map,
    )
    prefix = "vdki_zimage"
    c: GenerationSettings = {**ZIMAGE_DEFAULTS, **cfg}
    wf: Workflow = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": c["unet"], "weight_dtype": "default"}},
        "2": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": c["clip"], "type": "lumina2", "device": "default"},
        },
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": c["vae"]}},
        "4": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": 3.0}},
        "5": {"class_type": "ModelPatchLoader", "inputs": {"name": c["controlnet"]}},
        "6": {"class_type": "LoadImage", "inputs": {"image": control}},
        "7": {
            "class_type": "ZImageFunControlnet",
            "inputs": {
                "model": ["4", 0],
                "model_patch": ["5", 0],
                "vae": ["3", 0],
                "strength": c["strength"],
                "image": ["6", 0],
            },
        },
        "8": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": prompt}},
        "9": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["8", 0]}},
        "10": {
            "class_type": "EmptySD3LatentImage",
            "inputs": {"width": width, "height": height, "batch_size": 1},
        },
        "11": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["7", 0],
                "positive": ["8", 0],
                "negative": ["9", 0],
                "latent_image": ["10", 0],
                "seed": seed,
                "steps": c["steps"],
                "cfg": 1.0,
                "sampler_name": "res_multistep",
                "scheduler": "simple",
                "denoise": c["denoise"],
            },
        },
        "12": {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["3", 0]}},
        "13": {"class_type": "SaveImage", "inputs": {"images": ["12", 0], "filename_prefix": prefix}},
    }
    if inpaint_image is not None:
        wf["20"] = {"class_type": "LoadImage", "inputs": {"image": inpaint_image}}
        wf["21"] = {
            "class_type": "ImageScale",
            "inputs": {
                "image": ["20", 0],
                "upscale_method": "lanczos",
                "width": width,
                "height": height,
                "crop": "disabled",
            },
        }
        wf["7"]["inputs"]["inpaint_image"] = ["21", 0]
    if inpaint_mask is not None:
        wf["22"] = {"class_type": "LoadImageMask", "inputs": {"image": inpaint_mask, "channel": "red"}}
        wf["7"]["inputs"]["mask"] = ["22", 0]
    if init is not None and (c["denoise"] < 1.0 or denoise_map is not None):
        wf["14"] = {"class_type": "LoadImage", "inputs": {"image": init}}
        wf["15"] = {
            "class_type": "ImageScale",
            "inputs": {
                "image": ["14", 0],
                "upscale_method": "lanczos",
                "width": width,
                "height": height,
                "crop": "disabled",
            },
        }
        wf["16"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["15", 0], "vae": ["3", 0]}}
        wf["11"]["inputs"]["latent_image"] = ["16", 0]
        del wf["10"]
        if denoise_map is not None:
            wf["17"] = {"class_type": "LoadImageMask", "inputs": {"image": denoise_map, "channel": "red"}}
            wf["18"] = {
                "class_type": "SetLatentNoiseMask",
                "inputs": {"samples": ["16", 0], "mask": ["17", 0]},
            }
            wf["19"] = {"class_type": "DifferentialDiffusion", "inputs": {"model": ["7", 0], "strength": 1.0}}
            wf["11"]["inputs"].update(model=["19", 0], latent_image=["18", 0], denoise=1.0)
    return wf


async def viewport_to_photo_zimage(
    client: ComfyClient,
    control: Path,
    prompt: str,
    seed: int,
    size: tuple[int, int],
    cfg: GenerationSettings,
    inputs: ControlInputs[Path],
) -> bytes:
    """Upload control images and run a Z-Image workflow."""

    async def upload(path: Path | None) -> str | None:
        return await client.upload_image(path) if path is not None else None

    control_name = await client.upload_image(control)
    names = ControlInputs[str](
        await upload(inputs.init),
        await upload(inputs.inpaint_image),
        await upload(inputs.inpaint_mask),
        await upload(inputs.denoise_map),
    )
    wf = zimage_control_workflow(control_name, prompt, seed, size, cfg, names)
    return (await client.run(wf))[0]
