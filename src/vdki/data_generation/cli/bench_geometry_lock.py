"""Controlled benchmark of geometry-locking methods on pixel-aligned Filament viewports (pilot04).

IMPORTANT: Under FLUX 3 Klein's ModelSamplingFlux(shift=2.77259, exp=16.0), DifferentialDiffusion
compares denoise_mask >= sigma(step). On a 16-step schedule, even step 16/16 has sigma=0.516,
so mask values <= 0.50 never unlock on any step! The calibrated active thresholds are:
  0.00 -> 0/16 steps (100% frozen robot outpainting)
  0.75 -> 2/16 steps (steps 15-16, sigma <= 0.70: gentle surface polish)
  0.85 -> 4/16 steps (steps 13-16, sigma <= 0.84: medium relighting/texture)
  0.92 -> 6/16 steps (steps 11-16, sigma <= 0.91: strong surface realism)
  mount_denoise = 0.95 -> 8/16 steps (steps 9-16: turns flat CGI plates/pedestals into real steel)

Variants benchmarked on identical deterministic prompts & seeds (configs/prompts_a3.yaml):
  1. d00                  FLUX 3 Klein, robot=0.00 (0/16 steps, pure outpainting, no inward erosion)
  2. d75                  FLUX 3 Klein, robot=0.75 (2/16 steps, no inward erosion)
  3. d85                  FLUX 3 Klein, robot=0.85 (4/16 steps, no inward erosion)
  4. d92                  FLUX 3 Klein, robot=0.92 (6/16 steps, no inward erosion)
  5. a3_065               FLUX 3 Klein, old A3 baseline (robot=0.65, mount=0.85, old inward erosion)
  6. outpaint_relight     FLUX 3 Klein 2-Pass: Pass 1 = d00, Pass 2 = relight robot only (bg=0.0, denoise=0.45)
  7. zimage_depth_inpaint Z-Image-Turbo + Fun ControlNet Union 2.1 (MuJoCo Depth + native Inpaint Mask)
  8. zimage_depth_diff    Z-Image-Turbo + ControlNet (MuJoCo Depth + Diff. Diffusion robot=0.65 = 3/8 steps)
"""

import argparse
import asyncio
import tempfile
import time
from pathlib import Path

import aiohttp
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from vdki import dataset
from vdki.data_generation.image_generation.comfy import (
    ComfyClient,
    ControlInputs,
    GenerationConfig,
    comfy_server,
    denoise_map,
    depth_control,
    noise_background,
    output_size,
    relight_denoise_map,
    viewport_to_photo,
    viewport_to_photo_zimage,
)
from vdki.data_generation.image_generation.config import GenerationSettings, PromptConfig
from vdki.data_generation.image_generation.prompts import load_config, robot_description
from vdki.dataset.models import Metadata

DEFAULT_IDS = ["000003", "000008", "000015", "000020", "000027", "000032"]


RELIGHT_PROMPT = (
    "Relight and harmonize the industrial robot arm in <ref_image_0> so its lighting, specular reflections, "
    "ambient shadows, color temperature, and subtle camera grain match the surrounding factory hall seamlessly. "
    "Keep the robot's exact geometry, pose, link shapes, outline, colors, and pixel position completely unchanged. "
    "Keep the entire background, floor, and environment identical."
)


def build_prompts(
    cfg: PromptConfig, sid: str, vmeta: Metadata, rgb: Image.Image, mask: NDArray[np.bool_]
) -> tuple[str, str, int, dict[str, str]]:
    rng = np.random.default_rng([cfg["seed"], int(sid), 0])
    mtype = vmeta.get("mount", {}).get("type", "floor")
    choice = {k: str(rng.choice(v)) for k, v in cfg["variables"].items()}
    choice["mount"] = str(rng.choice(cfg["mount"][mtype]))
    flux_prompt = " ".join(cfg["template"].format(**choice).split())
    flux_prompt += " Only this single robot arm is in the scene; no other robots in the background."
    seed = int(rng.integers(2**31))

    rdesc = robot_description(vmeta["robot"], rgb, mask)
    zmount = {
        "floor": "The robot base is bolted directly to the factory floor without any pedestal.",
        "plate": "The robot base is bolted to a flat steel base plate on the floor.",
        "pedestal": "The robot stands on a box-shaped welded steel pedestal.",
        "table": "The robot is mounted on a steel workbench.",
    }[mtype]
    zprompt = (
        f"A real full-color photograph of a single {rdesc} industrial robot arm in {choice['setting']}. {zmount} "
        f"Only this single robot arm is in the scene, no other robots, no extra lamps or attachments on the arm. "
        f"{choice['lighting']}. {choice['camera']}. Deep depth of field: the background is as sharp and detailed "
        "as the robot, like a photo taken at f/8. Realistic metal and painted surfaces, "
        "natural shadows under the robot."
    )
    return flux_prompt, zprompt, seed, choice


async def run_benchmark(
    run_name: str, ids: list[str], variants: list[str], cfg: PromptConfig, address: str, overwrite: bool = False
) -> None:
    tmp = Path(tempfile.gettempdir())
    async with aiohttp.ClientSession() as session:
        client = ComfyClient(session, address)

        # Group by backend so ComfyUI keeps each UNet warm in VRAM
        flux_variants = [v for v in variants if not v.startswith("zimage")]
        zimage_variants = [v for v in variants if v.startswith("zimage")]

        for variant in flux_variants + zimage_variants:
            photos_name = f"{run_name}_{variant}"
            print(f"\n=== Variant: {photos_name} ===", flush=True)
            for idx, sid in enumerate(ids, 1):
                pf = dataset.photo_files(photos_name, sid)
                if pf["image"].exists() and not overwrite:
                    print(f"  [{idx}/{len(ids)}] {sid} already exists, skipping", flush=True)
                    continue
                vf = dataset.viewport_files(run_name, sid)
                vmeta = dataset.read_json(vf["meta"])
                rgb = Image.open(vf["rgb"])
                mask = np.array(Image.open(vf["mask"])) > 0
                mount = np.array(Image.open(vf["mount_mask"])) > 0 if vf["mount_mask"].exists() else np.zeros_like(mask)
                keep = mask | mount
                flux_prompt, zprompt, seed, choice = build_prompts(cfg, sid, vmeta, rgb, mask)
                rng = np.random.default_rng([cfg["seed"], int(sid), 0])

                t0 = time.time()
                if variant in ("d00", "d75", "d85", "d92"):
                    r_denoise = int(variant[1:]) / 100.0
                    init_path = tmp / f"vdki_tight_init_{run_name}_{sid}.png"
                    noise_background(rgb, keep, rng, tight=True).save(init_path)
                    dmap_path = tmp / f"vdki_dmap_{run_name}_{variant}_{sid}.png"
                    denoise_map(mask, r_denoise, mount, mount_denoise=0.95, feather=3, erode_robot=False).save(
                        dmap_path
                    )
                    png = await viewport_to_photo(
                        client,
                        vf["rgb"],
                        flux_prompt,
                        seed,
                        config=GenerationConfig(
                            steps=16,
                            megapixels=1.0,
                            ref_megapixels=1.0,
                            denoise=0.99,
                            map_denoise=1.0,
                        ),
                        init=init_path,
                        denoise_map_file=dmap_path,
                    )
                    meta_extra: dict[str, object] = {
                        "robot_denoise": r_denoise,
                        "mount_denoise": 0.95,
                        "erode_robot": False,
                        "feather": 3,
                    }

                elif variant == "a3_065":
                    init_path = tmp / f"vdki_a3_init_{run_name}_{sid}.png"
                    noise_background(rgb, keep, rng, tight=False).save(init_path)
                    dmap_path = tmp / f"vdki_dmap_{run_name}_{variant}_{sid}.png"
                    denoise_map(mask, 0.65, mount, mount_denoise=0.85, feather=6, erode_robot=True).save(dmap_path)
                    png = await viewport_to_photo(
                        client,
                        vf["rgb"],
                        flux_prompt,
                        seed,
                        config=GenerationConfig(
                            steps=16,
                            megapixels=1.0,
                            ref_megapixels=1.0,
                            denoise=0.99,
                            map_denoise=1.0,
                        ),
                        init=init_path,
                        denoise_map_file=dmap_path,
                    )
                    meta_extra = {
                        "robot_denoise": 0.65,
                        "mount_denoise": 0.85,
                        "erode_robot": True,
                        "feather": 6,
                    }

                elif variant == "outpaint_relight":
                    pass1_img = dataset.photo_files(f"{run_name}_d00", sid)["image"]
                    if not pass1_img.exists():
                        raise RuntimeError(f"outpaint_relight requires {pass1_img} (run d00 first)")
                    dmap_path = tmp / f"vdki_relight_dmap_{run_name}_{sid}.png"
                    relight_denoise_map(mask, mount, robot_strength=0.85, mount_strength=0.50, feather=4).save(
                        dmap_path
                    )
                    png = await viewport_to_photo(
                        client,
                        pass1_img,
                        RELIGHT_PROMPT,
                        seed + 1,
                        config=GenerationConfig(
                            steps=16,
                            megapixels=1.0,
                            ref_megapixels=1.0,
                            denoise=0.99,
                            map_denoise=0.45,
                        ),
                        init=pass1_img,
                        denoise_map_file=dmap_path,
                    )
                    meta_extra = {
                        "pass1": f"{run_name}_d00",
                        "map_denoise": 0.45,
                        "robot_strength": 0.85,
                        "mount_strength": 0.50,
                        "feather": 4,
                        "prompt": RELIGHT_PROMPT,
                    }

                elif variant == "zimage_depth_inpaint":
                    width, height = output_size(vf["rgb"], 1.0)
                    depth = np.load(vf["depth"])
                    ctrl_path = tmp / f"vdki_depth_ctrl_{run_name}_{sid}.png"
                    depth_control(depth, keep).resize((width, height), Image.Resampling.BILINEAR).save(ctrl_path)
                    inpaint_mask_path = tmp / f"vdki_zimg_inpmask_{run_name}_{sid}.png"
                    bg_mask = (~mask).astype(np.uint8) * 255
                    Image.fromarray(bg_mask).resize((width, height), Image.Resampling.NEAREST).save(inpaint_mask_path)
                    zcfg: GenerationSettings = {"steps": 8, "strength": 0.90, "denoise": 1.0}
                    png = await viewport_to_photo_zimage(
                        client,
                        ctrl_path,
                        zprompt,
                        seed,
                        (width, height),
                        zcfg,
                        ControlInputs(
                            init=None,
                            inpaint_image=vf["rgb"],
                            inpaint_mask=inpaint_mask_path,
                        ),
                    )
                    meta_extra = {"backend": "zimage_depth_inpaint", "strength": 0.90, "prompt": zprompt}

                elif variant == "zimage_depth_diff":
                    width, height = output_size(vf["rgb"], 1.0)
                    depth = np.load(vf["depth"])
                    ctrl_path = tmp / f"vdki_depth_ctrl_{run_name}_{sid}.png"
                    depth_control(depth, keep).resize((width, height), Image.Resampling.BILINEAR).save(ctrl_path)
                    init_path = tmp / f"vdki_tight_init_{run_name}_{sid}.png"
                    noise_background(rgb, keep, rng, tight=True).save(init_path)
                    dmap_path = tmp / f"vdki_zimg_dmap_{run_name}_{sid}.png"
                    denoise_map(mask, 0.65, mount, mount_denoise=0.85, feather=3, erode_robot=False).save(dmap_path)
                    zcfg = {"steps": 8, "strength": 0.85, "denoise": 0.99}
                    png = await viewport_to_photo_zimage(
                        client,
                        ctrl_path,
                        zprompt,
                        seed,
                        (width, height),
                        zcfg,
                        ControlInputs(
                            init=init_path,
                            denoise_map=dmap_path,
                        ),
                    )
                    meta_extra = {
                        "backend": "zimage_depth_diff",
                        "strength": 0.85,
                        "robot_denoise": 0.65,
                        "mount_denoise": 0.85,
                        "prompt": zprompt,
                    }

                else:
                    raise ValueError(f"Unknown variant: {variant}")

                pf["image"].parent.mkdir(parents=True, exist_ok=True)
                pf["image"].write_bytes(png)
                pf["check"].unlink(missing_ok=True)
                elapsed = round(time.time() - t0, 2)
                dataset.write_json(
                    pf["meta"],
                    {
                        "id": sid,
                        "viewport_run": run_name,
                        "variant": variant,
                        "seed": seed,
                        "prompt": meta_extra.get("prompt", flux_prompt),
                        "variables": choice,
                        "seconds": elapsed,
                        **meta_extra,
                    },
                )
                print(f"  [{idx}/{len(ids)}] {sid} ({vmeta['robot']})  {elapsed:.1f}s", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="pilot04")
    p.add_argument("--ids", default=",".join(DEFAULT_IDS))
    p.add_argument(
        "--variants", default="d00,d75,d85,d92,a3_065,outpaint_relight,zimage_depth_inpaint,zimage_depth_diff"
    )
    p.add_argument("--prompts", default="configs/prompts_a3.yaml")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    cfg = load_config(args.prompts)
    ids = args.ids.split(",")
    variants = args.variants.split(",")
    with comfy_server(cfg["comfy_dir"], cfg["address"]) as address:
        asyncio.run(run_benchmark(args.run, ids, variants, cfg, address, overwrite=args.overwrite))


if __name__ == "__main__":
    main()
