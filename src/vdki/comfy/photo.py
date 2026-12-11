"""viewport -> realistic photo with FLUX 3 Klein image edit."""

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from vdki.comfy.client import ComfyClient

WORKFLOWS = Path(__file__).parent / "workflows"
DEFAULT_UNET = "flux3-image-klein-int8-convrot.safetensors"


def output_size(image: Path, megapixels: float) -> tuple[int, int]:
    """Output size with the input's aspect ratio, ~`megapixels` MP, multiples of 16."""
    w, h = Image.open(image).size
    scale = math.sqrt(megapixels * 1024 * 1024 / (w * h))
    return round(w * scale / 16) * 16, round(h * scale / 16) * 16


def noise_background(rgb: Image.Image, keep: np.ndarray, rng: np.random.Generator, tight: bool = False) -> Image.Image:
    """The viewport with everything except `keep` (robot + mount) replaced by smooth random colour noise.
    Used as img2img start: the robot stays pinned in place, but no grey viewport floor survives the denoising,
    so FLUX has to invent the whole environment.
    tight=True uses the exact mask without outward dilation so zero grey floor leaks past the robot outline."""
    w, h = rgb.size
    layers = []
    for cells, weight in ((4, 0.55), (12, 0.3), (48, 0.15)):            # coarse colour fields ... fine texture
        grid = rng.uniform(0, 255, (max(2, cells * h // w), cells, 3)).astype(np.uint8)
        layers.append(np.asarray(Image.fromarray(grid).resize((w, h), Image.BICUBIC), dtype=float) * weight)
    noise = sum(layers)
    noise = 0.5 * noise + 0.5 * noise.mean(axis=2, keepdims=True)       # muted, not candy coloured
    noise = Image.fromarray(np.clip(noise, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(2))
    mask = Image.fromarray(keep.astype(np.uint8) * 255)
    if not tight:
        mask = mask.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.GaussianBlur(2))
    return Image.composite(rgb.convert("RGB"), noise, mask)


def edit_workflow(reference: str, prompt: str, seed: int, width: int, height: int, steps: int = 16,
                  ref_megapixels: float = 1.0, unet: str = DEFAULT_UNET, prefix: str = "vdki",
                  denoise: float = 1.0, init: str | None = None, denoise_map: str | None = None,
                  map_denoise: float = 1.0) -> dict:
    """Fill the edit workflow template. `reference` is an image name already uploaded to ComfyUI.
    denoise < 1: start from the encoded reference instead of pure noise (img2img). This pins the composition --
    robot size and position -- which FLUX otherwise sometimes changes; lower values keep more of the viewport.
    init: uploaded image to start img2img from instead of the reference (e.g. noise_background).
    denoise_map: uploaded greyscale image (see denoise_map()) -> differential diffusion: every pixel gets its own
    denoise strength (white = `map_denoise`). Background regenerated completely, robot only re-textured, so its
    geometry cannot drift. Overrides `denoise` on the KSampler with `map_denoise`."""
    wf = json.loads((WORKFLOWS / "flux3_klein_edit.json").read_text())
    wf["1"]["inputs"]["unet_name"] = unet
    wf["4"]["inputs"].update(width=width, height=height)
    wf["5"]["inputs"]["text"] = prompt
    wf["7"]["inputs"].update(width=width, height=height)
    wf["8"]["inputs"].update(seed=seed, steps=steps)
    wf["10"]["inputs"]["filename_prefix"] = prefix
    wf["11"]["inputs"]["image"] = reference
    wf["12"]["inputs"]["resolution.megapixels"] = ref_megapixels
    if denoise < 1.0:
        source = ["11", 0]
        if init is not None:
            wf["15"] = {"class_type": "LoadImage", "inputs": {"image": init}}
            source = ["15", 0]
        wf["13"] = {"class_type": "ImageScale", "inputs": {"image": source, "upscale_method": "lanczos",
                                                           "width": width, "height": height, "crop": "disabled"}}
        wf["14"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["13", 0], "vae": ["3", 0]}}
        wf["8"]["inputs"].update(latent_image=["14", 0], denoise=denoise)
        del wf["7"]
    if denoise_map is not None:
        if "14" not in wf:   # needs an encoded start image
            return edit_workflow(reference, prompt, seed, width, height, steps, ref_megapixels, unet, prefix,
                                 denoise=0.99, init=init, denoise_map=denoise_map, map_denoise=map_denoise)
        wf["16"] = {"class_type": "LoadImageMask", "inputs": {"image": denoise_map, "channel": "red"}}
        wf["17"] = {"class_type": "SetLatentNoiseMask", "inputs": {"samples": ["14", 0], "mask": ["16", 0]}}
        wf["18"] = {"class_type": "DifferentialDiffusion", "inputs": {"model": ["4", 0], "strength": 1.0}}
        wf["8"]["inputs"].update(model=["18", 0], latent_image=["17", 0], denoise=map_denoise)
    return wf


def denoise_map(robot: np.ndarray, robot_denoise: float, mount: np.ndarray | None = None,
                mount_denoise: float | None = None, feather: int = 6, erode_robot: bool = True) -> Image.Image:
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


def relight_denoise_map(robot: np.ndarray, mount: np.ndarray | None = None,
                        robot_strength: float = 0.90, mount_strength: float = 0.40,
                        feather: int = 5) -> Image.Image:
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


def flux2_edit_workflow(reference: str, prompt: str, seed: int, width: int, height: int, steps: int,
                        unet: str, clip: str, vae: str = "flux2-vae.safetensors", ref_megapixels: float = 1.0,
                        denoise: float = 1.0, init: str | None = None, denoise_map: str | None = None,
                        prefix: str = "vdki") -> dict:
    """FLUX.2 Klein (4B/9B) edit, after ComfyUI's template image_flux2_klein_image_edit_9b_distilled: the
    reference image as ReferenceLatent on the (zeroed) conditioning, Flux2Scheduler sigmas, cfg 1.
    img2img / differential diffusion work like in edit_workflow (`denoise`, `init`, `denoise_map`)."""
    wf = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": clip, "type": "flux2", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": vae}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": prompt}},
        "5": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["4", 0]}},
        "6": {"class_type": "LoadImage", "inputs": {"image": reference}},
        "7": {"class_type": "ImageScaleToTotalPixels", "inputs": {"image": ["6", 0], "upscale_method": "lanczos",
                                                                   "megapixels": ref_megapixels, "resolution_steps": 1}},
        "8": {"class_type": "VAEEncode", "inputs": {"pixels": ["7", 0], "vae": ["3", 0]}},
        "9": {"class_type": "ReferenceLatent", "inputs": {"conditioning": ["4", 0], "latent": ["8", 0]}},
        "10": {"class_type": "ReferenceLatent", "inputs": {"conditioning": ["5", 0], "latent": ["8", 0]}},
        "11": {"class_type": "CFGGuider", "inputs": {"model": ["1", 0], "positive": ["9", 0], "negative": ["10", 0],
                                                     "cfg": 1.0}},
        "12": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "13": {"class_type": "Flux2Scheduler", "inputs": {"steps": steps, "width": width, "height": height}},
        "14": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "15": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}},
        "16": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["14", 0], "guider": ["11", 0],
                                                                 "sampler": ["12", 0], "sigmas": ["13", 0],
                                                                 "latent_image": ["15", 0]}},
        "17": {"class_type": "VAEDecode", "inputs": {"samples": ["16", 0], "vae": ["3", 0]}},
        "18": {"class_type": "SaveImage", "inputs": {"images": ["17", 0], "filename_prefix": prefix}},
    }
    if denoise < 1.0 or denoise_map is not None:
        source = ["6", 0]
        if init is not None:
            wf["20"] = {"class_type": "LoadImage", "inputs": {"image": init}}
            source = ["20", 0]
        wf["21"] = {"class_type": "ImageScale", "inputs": {"image": source, "upscale_method": "lanczos",
                                                           "width": width, "height": height, "crop": "disabled"}}
        wf["22"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["21", 0], "vae": ["3", 0]}}
        wf["16"]["inputs"]["latent_image"] = ["22", 0]
        del wf["15"]
        if denoise_map is not None:   # full schedule, the map sets the per-pixel strength
            wf["23"] = {"class_type": "LoadImageMask", "inputs": {"image": denoise_map, "channel": "red"}}
            wf["24"] = {"class_type": "SetLatentNoiseMask", "inputs": {"samples": ["22", 0], "mask": ["23", 0]}}
            wf["25"] = {"class_type": "DifferentialDiffusion", "inputs": {"model": ["1", 0], "strength": 1.0}}
            wf["11"]["inputs"]["model"] = ["25", 0]
            wf["16"]["inputs"]["latent_image"] = ["24", 0]
        else:                          # img2img: only the last `denoise` part of the schedule
            wf["26"] = {"class_type": "SplitSigmasDenoise", "inputs": {"sigmas": ["13", 0], "denoise": denoise}}
            wf["16"]["inputs"]["sigmas"] = ["26", 1]
    return wf


async def viewport_to_photo_flux2(client: ComfyClient, viewport: Path, prompt: str, seed: int, g: dict,
                                  init: Path | None = None, denoise_map_file: Path | None = None) -> bytes:
    """Like viewport_to_photo, with FLUX.2 Klein; `g` is the generation config (unet, clip, steps, ...)."""
    width, height = output_size(viewport, g["megapixels"])
    reference = await client.upload_image(viewport)
    init_name = await client.upload_image(init) if init is not None else None
    map_name = await client.upload_image(denoise_map_file) if denoise_map_file is not None else None
    wf = flux2_edit_workflow(reference, prompt, seed, width, height, g["steps"], g["unet"], g["clip"],
                             g.get("vae", "flux2-vae.safetensors"), g["ref_megapixels"], g.get("denoise", 1.0),
                             init_name, map_name)
    return (await client.run(wf))[0]


async def viewport_to_photo(client: ComfyClient, viewport: Path, prompt: str, seed: int, steps: int = 16,
                            megapixels: float = 1.0, ref_megapixels: float = 1.0,
                            unet: str = DEFAULT_UNET, denoise: float = 1.0, init: Path | None = None,
                            denoise_map_file: Path | None = None, map_denoise: float = 1.0) -> bytes:
    """Turn a viewport image into a photo. Refer to the viewport as <ref_image_0> in `prompt`.
    Returns PNG bytes; the output keeps the viewport's aspect ratio."""
    width, height = output_size(viewport, megapixels)
    reference = await client.upload_image(viewport)
    init_name = await client.upload_image(init) if init is not None else None
    map_name = await client.upload_image(denoise_map_file) if denoise_map_file is not None else None
    wf = edit_workflow(reference, prompt, seed, width, height, steps, ref_megapixels, unet, denoise=denoise,
                       init=init_name, denoise_map=map_name, map_denoise=map_denoise)
    return (await client.run(wf))[0]


# --- backend B: Z-Image-Turbo + Fun ControlNet Union (hard structure control from the MuJoCo render) -------------------

ZIMAGE_DEFAULTS = {
    "unet": "z_image_turbo_int8_convrot.safetensors",
    "clip": "qwen_3_4b_fp8_mixed.safetensors",
    "vae": "ae.safetensors",
    "controlnet": "Z-Image-Turbo-Fun-Controlnet-Union-2.1-2602-8steps.safetensors",
    "steps": 8,
    "strength": 0.85,      # control_context_scale; the model card recommends 0.65-1.0
    "denoise": 1.0,        # < 1: img2img from `init` (keeps the robot's colours, the prompt alone may not)
}


def canny_control(rgb: Image.Image, keep: np.ndarray, low: int = 60, high: int = 160) -> Image.Image:
    """Edges of robot and mount only (no floor grid, no horizon): white lines on black, as the ControlNet expects."""
    import cv2
    gray = cv2.cvtColor(np.asarray(rgb.convert("RGB")), cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, low, high)
    outline = cv2.Canny(keep.astype(np.uint8) * 255, 50, 150)          # silhouette even where contrast is low
    edges = np.maximum(edges, outline)
    region = cv2.dilate(keep.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    edges[~region] = 0
    return Image.fromarray(edges).convert("RGB")


def depth_control(depth: np.ndarray, keep: np.ndarray) -> Image.Image:
    """Inverse-depth (disparity) map of robot and mount only (near = bright 255, far = dark, background = 0).
    Matches DepthAnything / MiDaS convention expected by Z-Image-Turbo-Fun-Controlnet-Union-2.1 without forcing
    a flat empty floor plane into the generated hall."""
    inv = np.zeros_like(depth, dtype=np.float32)
    valid = keep & np.isfinite(depth) & (depth > 1e-4)
    if valid.any():
        d = 1.0 / depth[valid]
        lo, hi = float(np.percentile(d, 1)), float(np.percentile(d, 99))
        norm = np.clip((d - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        inv[valid] = 0.35 + 0.65 * norm
    u8 = np.clip(inv * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(u8).convert("RGB")


def zimage_control_workflow(control: str, prompt: str, seed: int, width: int, height: int, cfg: dict,
                            init: str | None = None, inpaint_image: str | None = None,
                            inpaint_mask: str | None = None, denoise_map: str | None = None,
                            prefix: str = "vdki_zimage") -> dict:
    c = {**ZIMAGE_DEFAULTS, **cfg}
    wf = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": c["unet"], "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": c["clip"], "type": "lumina2", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": c["vae"]}},
        "4": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": 3.0}},
        "5": {"class_type": "ModelPatchLoader", "inputs": {"name": c["controlnet"]}},
        "6": {"class_type": "LoadImage", "inputs": {"image": control}},
        "7": {"class_type": "ZImageFunControlnet", "inputs": {"model": ["4", 0], "model_patch": ["5", 0],
                                                             "vae": ["3", 0], "strength": c["strength"],
                                                             "image": ["6", 0]}},
        "8": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": prompt}},
        "9": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["8", 0]}},
        "10": {"class_type": "EmptySD3LatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}},
        "11": {"class_type": "KSampler", "inputs": {"model": ["7", 0], "positive": ["8", 0], "negative": ["9", 0],
                                                    "latent_image": ["10", 0], "seed": seed, "steps": c["steps"],
                                                    "cfg": 1.0, "sampler_name": "res_multistep",
                                                    "scheduler": "simple", "denoise": c["denoise"]}},
        "12": {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["3", 0]}},
        "13": {"class_type": "SaveImage", "inputs": {"images": ["12", 0], "filename_prefix": prefix}},
    }
    if inpaint_image is not None:
        wf["20"] = {"class_type": "LoadImage", "inputs": {"image": inpaint_image}}
        wf["21"] = {"class_type": "ImageScale", "inputs": {"image": ["20", 0], "upscale_method": "lanczos",
                                                           "width": width, "height": height, "crop": "disabled"}}
        wf["7"]["inputs"]["inpaint_image"] = ["21", 0]
    if inpaint_mask is not None:
        wf["22"] = {"class_type": "LoadImageMask", "inputs": {"image": inpaint_mask, "channel": "red"}}
        wf["7"]["inputs"]["mask"] = ["22", 0]
    if init is not None and (c["denoise"] < 1.0 or denoise_map is not None):
        wf["14"] = {"class_type": "LoadImage", "inputs": {"image": init}}
        wf["15"] = {"class_type": "ImageScale", "inputs": {"image": ["14", 0], "upscale_method": "lanczos",
                                                           "width": width, "height": height, "crop": "disabled"}}
        wf["16"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["15", 0], "vae": ["3", 0]}}
        wf["11"]["inputs"]["latent_image"] = ["16", 0]
        del wf["10"]
        if denoise_map is not None:
            wf["17"] = {"class_type": "LoadImageMask", "inputs": {"image": denoise_map, "channel": "red"}}
            wf["18"] = {"class_type": "SetLatentNoiseMask", "inputs": {"samples": ["16", 0], "mask": ["17", 0]}}
            wf["19"] = {"class_type": "DifferentialDiffusion", "inputs": {"model": ["7", 0], "strength": 1.0}}
            wf["11"]["inputs"].update(model=["19", 0], latent_image=["18", 0], denoise=1.0)
    return wf


async def viewport_to_photo_zimage(client: ComfyClient, control: Path, prompt: str, seed: int, width: int,
                                   height: int, cfg: dict, init: Path | None = None,
                                   inpaint_image: Path | None = None, inpaint_mask: Path | None = None,
                                   denoise_map_file: Path | None = None) -> bytes:
    """Photo from a text prompt, structure locked by `control` (canny or depth image at output size)."""
    control_name = await client.upload_image(control)
    init_name = await client.upload_image(init) if init is not None else None
    inp_img_name = await client.upload_image(inpaint_image) if inpaint_image is not None else None
    inp_mask_name = await client.upload_image(inpaint_mask) if inpaint_mask is not None else None
    dmap_name = await client.upload_image(denoise_map_file) if denoise_map_file is not None else None
    wf = zimage_control_workflow(control_name, prompt, seed, width, height, cfg, init_name,
                                 inp_img_name, inp_mask_name, dmap_name)
    return (await client.run(wf))[0]
