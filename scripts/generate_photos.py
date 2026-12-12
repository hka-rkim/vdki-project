"""Step 2: turn the viewports of a run into realistic photos with ComfyUI / FLUX 3 Klein.

    uv run --extra data-generation scripts/generate_photos.py --run run_01 --prompts configs/prompts.yaml

Uses a running ComfyUI server or starts (and afterwards stops) one from `comfy_dir`.
Samples that already have a photo are skipped, so an interrupted run can simply be restarted.
With --redo-rejected, photos that scripts/check_photos.py rejected are generated again with a new seed.
"""

import argparse
import asyncio
import tempfile
import time
from pathlib import Path

import aiohttp
import numpy as np
from PIL import Image

from vdki import dataset
from vdki.data_generation.image_generation.comfy import (
    ComfyClient,
    ControlInputs,
    GenerationConfig,
    canny_control,
    comfy_server,
    denoise_map,
    noise_background,
    output_size,
    viewport_to_photo,
    viewport_to_photo_flux2,
    viewport_to_photo_zimage,
)
from vdki.data_generation.image_generation.config import PromptConfig
from vdki.data_generation.image_generation.prompts import build_prompt, is_small_robot, load_config, robot_description


def select_ids(args: argparse.Namespace) -> list[str]:
    src = dataset.viewport_dir(args.run)
    if args.ids:
        ids = args.ids.split(",")
    elif args.per_robot_limit:
        counts: dict[str, int] = {}
        ids = []
        for sid in dataset.list_ids(src):
            rob = dataset.read_json(dataset.viewport_files(args.run, sid)["meta"])["robot"]
            if counts.get(rob, 0) < args.per_robot_limit:
                counts[rob] = counts.get(rob, 0) + 1
                ids.append(sid)
        if args.limit:
            ids = ids[: args.limit]
    else:
        ids = dataset.list_ids(src)[: args.limit]

    def needed(sid: str) -> bool:
        f = dataset.photo_files(args.photos, sid)
        if not f["image"].exists():
            return True
        return args.redo_rejected and f["check"].exists() and not dataset.read_json(f["check"])["ok"]

    return [sid for sid in ids if needed(sid)]


async def run(args: argparse.Namespace, cfg: PromptConfig, address: str) -> None:
    out = dataset.photo_dir(args.photos)
    todo = select_ids(args)
    print(f"{len(todo)} to generate", flush=True)
    dataset.write_json(out / "run.json", {"prompts": cfg})
    g = cfg["generation"]

    async with aiohttp.ClientSession() as s:
        client = ComfyClient(s, address, verbose=args.verbose)
        for i, sid in enumerate(todo, 1):
            files = dataset.photo_files(args.photos, sid)
            attempt = dataset.read_json(files["meta"]).get("attempt", 0) + 1 if files["meta"].exists() else 0
            rng = np.random.default_rng([cfg["seed"], int(sid), attempt])
            vf = dataset.viewport_files(args.run, sid)
            vmeta = dataset.read_json(vf["meta"])
            rgb = Image.open(vf["rgb"])
            mask = np.array(Image.open(vf["mask"])) > 0
            mount = np.array(Image.open(vf["mount_mask"])) > 0 if vf["mount_mask"].exists() else np.zeros_like(mask)
            keep = mask | mount
            prompt, choice = build_prompt(
                cfg,
                rng,
                vmeta.get("mount", {}).get("type", "floor"),
                robot_description(vmeta["robot"], rgb, mask),
                vmeta.get("camera_sampling", {}).get("elevation_deg"),
                tool=vmeta.get("tool", {}).get("type", "none"),
                is_small=is_small_robot(vmeta),
            )
            seed = int(rng.integers(2**31))
            retries = g.get("retry_denoise", [])
            denoise = (
                g.get("denoise", 1.0)
                if attempt == 0
                else retries[min(attempt, len(retries)) - 1]
                if retries
                else g.get("denoise", 1.0)
            )
            t0 = time.time()
            tmp = Path(tempfile.gettempdir())
            init = None
            if denoise < 1.0 and g.get("init", "viewport") == "noise":  # img2img start without the grey viewport
                init = tmp / f"vdki_init_{sid}.png"
                noise_background(rgb, keep, rng, tight=g.get("tight_init", False)).save(init)
            if g.get("backend", "flux_klein") == "zimage":
                width, height = output_size(vf["rgb"], g["megapixels"])
                control = tmp / f"vdki_control_{sid}.png"
                canny_control(rgb, keep).resize((width, height), Image.Resampling.NEAREST).save(control)
                png = await viewport_to_photo_zimage(
                    client, control, prompt, seed, (width, height), {**g, "denoise": denoise}, ControlInputs(init=init)
                )
            else:
                dmap = None
                if g.get("robot_denoise") is not None:  # differential diffusion: background new, robot re-textured
                    dmap = tmp / f"vdki_dmap_{sid}.png"
                    denoise_map(
                        mask,
                        g["robot_denoise"],
                        mount,
                        g.get("mount_denoise"),
                        feather=g.get("feather", 6),
                        erode_robot=g.get("erode_robot", True),
                    ).save(dmap)
                if g.get("backend") == "flux2":
                    png = await viewport_to_photo_flux2(
                        client,
                        vf["rgb"],
                        prompt,
                        seed,
                        {**g, "denoise": denoise},
                        init=init,
                        denoise_map_file=dmap,
                    )
                else:
                    png = await viewport_to_photo(
                        client,
                        vf["rgb"],
                        prompt,
                        seed,
                        config=GenerationConfig(
                            steps=g["steps"],
                            megapixels=g["megapixels"],
                            ref_megapixels=g["ref_megapixels"],
                            unet=g["unet"],
                            denoise=denoise,
                        ),
                        init=init,
                        denoise_map_file=dmap,
                    )
            files["image"].write_bytes(png)
            files["check"].unlink(missing_ok=True)  # the old check belonged to the previous photo
            dataset.write_json(
                files["meta"],
                {
                    "id": sid,
                    "viewport_run": args.run,
                    "attempt": attempt,
                    "seed": seed,
                    "denoise": denoise,
                    "init": g.get("init", "viewport") if denoise < 1 else None,
                    "prompt": prompt,
                    "variables": choice,
                    "generation": g,
                    "seconds": round(time.time() - t0, 2),
                },
            )
            print(
                f"[{i}/{len(todo)}] {sid}  attempt {attempt}  denoise {denoise}  {time.time() - t0:.1f}s  "
                f"{choice['setting'][:50]}",
                flush=True,
            )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="viewport run")
    p.add_argument("--photos", help="photo folder name under data/photos (default: same as --run)")
    p.add_argument("--prompts", default="configs/prompts.yaml")
    p.add_argument("--limit", type=int, help="only the first N viewports")
    p.add_argument("--per-robot-limit", type=int, help="only the first N viewports per robot (preserves class balance)")
    p.add_argument("--ids", help="comma-separated sample ids to generate")
    p.add_argument("--verbose", action="store_true", help="show sampling steps")
    p.add_argument("--redo-rejected", action="store_true", help="regenerate photos rejected by check_photos.py")
    args = p.parse_args()
    args.photos = args.photos or args.run
    cfg = load_config(args.prompts)
    with comfy_server(cfg["comfy_dir"], cfg["address"]) as address:
        asyncio.run(run(args, cfg, address))


if __name__ == "__main__":
    main()
