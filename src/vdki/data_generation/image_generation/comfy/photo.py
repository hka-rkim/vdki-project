"""viewport -> realistic photo with FLUX 3 Klein image edit."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageFilter

from ..config import GenerationSettings
from .client import ComfyClient, Workflow

WORKFLOWS = Path(__file__).parent / "workflows"
DEFAULT_UNET = "flux3-image-klein-int8-convrot.safetensors"


def output_size(image: Path, megapixels: float) -> tuple[int, int]:
    """Output size with the input's aspect ratio, ~`megapixels` MP, multiples of 16."""
    w, h = Image.open(image).size
    scale = math.sqrt(megapixels * 1024 * 1024 / (w * h))
    return round(w * scale / 16) * 16, round(h * scale / 16) * 16


def noise_background(
    rgb: Image.Image, keep: NDArray[np.bool_], rng: np.random.Generator, tight: bool = False
) -> Image.Image:
    """The viewport with everything except `keep` (robot + mount) replaced by smooth random colour noise.
    Used as img2img start: the robot stays pinned in place, but no grey viewport floor survives the denoising,
    so FLUX has to invent the whole environment.
    tight=True uses the exact mask without outward dilation so zero grey floor leaks past the robot outline."""
    w, h = rgb.size
    layers = []
    for cells, weight in ((4, 0.55), (12, 0.3), (48, 0.15)):  # coarse colour fields ... fine texture
        grid = rng.uniform(0, 255, (max(2, cells * h // w), cells, 3)).astype(np.uint8)
        layers.append(
            np.asarray(Image.fromarray(grid).resize((w, h), Image.Resampling.BICUBIC), dtype=np.float64) * weight
        )
    noise = np.sum(layers, axis=0)
    noise = 0.5 * noise + 0.5 * noise.mean(axis=2, keepdims=True)  # muted, not candy coloured
    texture = Image.fromarray(np.clip(noise, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(2))
    mask = Image.fromarray(keep.astype(np.uint8) * 255)
    if not tight:
        mask = mask.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.GaussianBlur(2))
    return Image.composite(rgb.convert("RGB"), texture, mask)


@dataclass(frozen=True, kw_only=True)
class GenerationConfig:
    steps: int = 16
    megapixels: float = 1.0
    ref_megapixels: float = 1.0
    unet: str = DEFAULT_UNET
    denoise: float = 1.0
    map_denoise: float = 1.0
    prefix: str = "vdki"


def edit_workflow(
    reference: str,
    prompt: str,
    seed: int,
    size: tuple[int, int],
    config: GenerationConfig,
    init: str | None = None,
    denoise_map: str | None = None,
) -> Workflow:
    """Fill the edit workflow template. `reference` is an image name already uploaded to ComfyUI.
    denoise < 1: start from the encoded reference instead of pure noise (img2img). This pins the composition --
    robot size and position -- which FLUX otherwise sometimes changes; lower values keep more of the viewport.
    init: uploaded image to start img2img from instead of the reference (e.g. noise_background).
    denoise_map: uploaded greyscale image (see denoise_map()) -> differential diffusion: every pixel gets its own
    denoise strength (white = `map_denoise`). Background regenerated completely, robot only re-textured, so its
    geometry cannot drift. Overrides `denoise` on the KSampler with `map_denoise`."""
    width, height = size
    wf: Workflow = json.loads((WORKFLOWS / "flux3_klein_edit.json").read_text())
    wf["1"]["inputs"]["unet_name"] = config.unet
    wf["4"]["inputs"].update(width=width, height=height)
    wf["5"]["inputs"]["text"] = prompt
    wf["7"]["inputs"].update(width=width, height=height)
    wf["8"]["inputs"].update(seed=seed, steps=config.steps)
    wf["10"]["inputs"]["filename_prefix"] = config.prefix
    wf["11"]["inputs"]["image"] = reference
    wf["12"]["inputs"]["resolution.megapixels"] = config.ref_megapixels
    if config.denoise < 1.0 or denoise_map is not None:
        source = ["11", 0]
        if init is not None:
            wf["15"] = {"class_type": "LoadImage", "inputs": {"image": init}}
            source = ["15", 0]
        wf["13"] = {
            "class_type": "ImageScale",
            "inputs": {
                "image": source,
                "upscale_method": "lanczos",
                "width": width,
                "height": height,
                "crop": "disabled",
            },
        }
        wf["14"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["13", 0], "vae": ["3", 0]}}
        wf["8"]["inputs"].update(latent_image=["14", 0], denoise=config.denoise)
        del wf["7"]
    if denoise_map is not None:
        wf["16"] = {"class_type": "LoadImageMask", "inputs": {"image": denoise_map, "channel": "red"}}
        wf["17"] = {"class_type": "SetLatentNoiseMask", "inputs": {"samples": ["14", 0], "mask": ["16", 0]}}
        wf["18"] = {"class_type": "DifferentialDiffusion", "inputs": {"model": ["4", 0], "strength": 1.0}}
        wf["8"]["inputs"].update(model=["18", 0], latent_image=["17", 0], denoise=config.map_denoise)
    return wf


def denoise_map(
    robot: NDArray[np.bool_],
    robot_denoise: float,
    mount: NDArray[np.bool_] | None = None,
    mount_denoise: float | None = None,
    feather: int = 6,
    erode_robot: bool = True,
) -> Image.Image:
    """Greyscale map for differential diffusion: background 1.0, mount `mount_denoise` (default: like the robot),
    robot `robot_denoise`, soft edges. The mount may change more than the robot: it only has to stay in place,
    while the robot's shape carries the labels.
    erode_robot=False keeps every pixel inside `robot` strictly at `robot_denoise` (no inward erosion on thin links)
    and feathers only into the surrounding pixels."""
    m = np.ones(robot.shape, np.float32)
    if mount is not None:
        m[mount] = robot_denoise if mount_denoise is None else mount_denoise
    m[robot] = robot_denoise
    img = Image.fromarray((m * 255).astype(np.uint8))
    if erode_robot:
        # MaxFilter grows the brighter (noisier) side by 2 px, so the outline itself is repainted with the surroundings
        return img.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.GaussianBlur(feather))
    blurred = np.asarray(img.filter(ImageFilter.GaussianBlur(feather)), np.float32) / 255.0
    out = np.where(robot, robot_denoise, blurred)
    return Image.fromarray(np.clip(out * 255, 0, 255).astype(np.uint8))


def relight_denoise_map(
    robot: NDArray[np.bool_],
    mount: NDArray[np.bool_] | None = None,
    robot_strength: float = 0.90,
    mount_strength: float = 0.40,
    feather: int = 5,
) -> Image.Image:
    """Greyscale map for Pass-2 relighting: background 0.0 (completely frozen), robot `robot_strength`,
    mount `mount_strength`, feathered softly outward so lighting & contact shadows blend seamlessly."""
    m = np.zeros(robot.shape, np.float32)
    if mount is not None:
        m[mount] = mount_strength
    m[robot] = robot_strength
    img = Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(5))
    blurred = np.asarray(img.filter(ImageFilter.GaussianBlur(feather)), np.float32) / 255.0
    out = np.where(robot, np.maximum(blurred, robot_strength), blurred)
    return Image.fromarray(np.clip(out * 255, 0, 255).astype(np.uint8))


def flux2_edit_workflow(
    reference: str,
    prompt: str,
    seed: int,
    size: tuple[int, int],
    config: GenerationSettings,
    init: str | None = None,
    denoise_map: str | None = None,
) -> Workflow:
    """FLUX.2 Klein (4B/9B) edit, after ComfyUI's template image_flux2_klein_image_edit_9b_distilled: the
    reference image as ReferenceLatent on the (zeroed) conditioning, Flux2Scheduler sigmas, cfg 1.
    img2img / differential diffusion work like in edit_workflow (`denoise`, `init`, `denoise_map`)."""
    width, height = size
    steps, unet, clip = config["steps"], config["unet"], config["clip"]
    vae = config.get("vae", "flux2-vae.safetensors")
    ref_megapixels = config["ref_megapixels"]
    denoise = config.get("denoise", 1.0)
    prefix = "vdki"
    wf: Workflow = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet, "weight_dtype": "default"}},
        "2": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": clip, "type": "flux2", "device": "default"},
        },
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": vae}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": prompt}},
        "5": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["4", 0]}},
        "6": {"class_type": "LoadImage", "inputs": {"image": reference}},
        "7": {
            "class_type": "ImageScaleToTotalPixels",
            "inputs": {
                "image": ["6", 0],
                "upscale_method": "lanczos",
                "megapixels": ref_megapixels,
                "resolution_steps": 1,
            },
        },
        "8": {"class_type": "VAEEncode", "inputs": {"pixels": ["7", 0], "vae": ["3", 0]}},
        "9": {"class_type": "ReferenceLatent", "inputs": {"conditioning": ["4", 0], "latent": ["8", 0]}},
        "10": {"class_type": "ReferenceLatent", "inputs": {"conditioning": ["5", 0], "latent": ["8", 0]}},
        "11": {
            "class_type": "CFGGuider",
            "inputs": {"model": ["1", 0], "positive": ["9", 0], "negative": ["10", 0], "cfg": 1.0},
        },
        "12": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "13": {"class_type": "Flux2Scheduler", "inputs": {"steps": steps, "width": width, "height": height}},
        "14": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "15": {
            "class_type": "EmptyFlux2LatentImage",
            "inputs": {"width": width, "height": height, "batch_size": 1},
        },
        "16": {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {
                "noise": ["14", 0],
                "guider": ["11", 0],
                "sampler": ["12", 0],
                "sigmas": ["13", 0],
                "latent_image": ["15", 0],
            },
        },
        "17": {"class_type": "VAEDecode", "inputs": {"samples": ["16", 0], "vae": ["3", 0]}},
        "18": {"class_type": "SaveImage", "inputs": {"images": ["17", 0], "filename_prefix": prefix}},
    }
    if denoise < 1.0 or denoise_map is not None:
        source = ["6", 0]
        if init is not None:
            wf["20"] = {"class_type": "LoadImage", "inputs": {"image": init}}
            source = ["20", 0]
        wf["21"] = {
            "class_type": "ImageScale",
            "inputs": {
                "image": source,
                "upscale_method": "lanczos",
                "width": width,
                "height": height,
                "crop": "disabled",
            },
        }
        wf["22"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["21", 0], "vae": ["3", 0]}}
        wf["16"]["inputs"]["latent_image"] = ["22", 0]
        del wf["15"]
        if denoise_map is not None:  # full schedule, the map sets the per-pixel strength
            wf["23"] = {"class_type": "LoadImageMask", "inputs": {"image": denoise_map, "channel": "red"}}
            wf["24"] = {
                "class_type": "SetLatentNoiseMask",
                "inputs": {"samples": ["22", 0], "mask": ["23", 0]},
            }
            wf["25"] = {"class_type": "DifferentialDiffusion", "inputs": {"model": ["1", 0], "strength": 1.0}}
            wf["11"]["inputs"]["model"] = ["25", 0]
            wf["16"]["inputs"]["latent_image"] = ["24", 0]
        else:  # img2img: only the last `denoise` part of the schedule
            wf["26"] = {
                "class_type": "SplitSigmasDenoise",
                "inputs": {"sigmas": ["13", 0], "denoise": denoise},
            }
            wf["16"]["inputs"]["sigmas"] = ["26", 1]
    return wf


async def viewport_to_photo_flux2(
    client: ComfyClient,
    viewport: Path,
    prompt: str,
    seed: int,
    g: GenerationSettings,
    init: Path | None = None,
    denoise_map_file: Path | None = None,
) -> bytes:
    """Like viewport_to_photo, with FLUX.2 Klein; `g` is the generation config (unet, clip, steps, ...)."""
    width, height = output_size(viewport, g["megapixels"])
    reference = await client.upload_image(viewport)
    init_name = await client.upload_image(init) if init is not None else None
    map_name = await client.upload_image(denoise_map_file) if denoise_map_file is not None else None
    wf = flux2_edit_workflow(reference, prompt, seed, (width, height), g, init_name, map_name)
    return (await client.run(wf))[0]


async def viewport_to_photo(
    client: ComfyClient,
    viewport: Path,
    prompt: str,
    seed: int,
    config: GenerationConfig,
    init: Path | None = None,
    denoise_map_file: Path | None = None,
) -> bytes:
    """Turn a viewport image into a photo. Refer to the viewport as <ref_image_0> in `prompt`.
    Returns PNG bytes; the output keeps the viewport's aspect ratio."""
    width, height = output_size(viewport, config.megapixels)
    reference = await client.upload_image(viewport)
    init_name = await client.upload_image(init) if init is not None else None
    map_name = await client.upload_image(denoise_map_file) if denoise_map_file is not None else None
    wf = edit_workflow(reference, prompt, seed, (width, height), config, init_name, map_name)
    return (await client.run(wf))[0]
