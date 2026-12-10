"""Step 2: turn the viewports of a run into realistic photos with ComfyUI / FLUX 3 Klein.

    uv run scripts/generate_photos.py --run run01 --prompts configs/prompts.yaml

Uses a running ComfyUI server or starts (and afterwards stops) one from `comfy_dir`.
Samples that already have a photo are skipped, so an interrupted run can simply be restarted.
"""

import argparse
import asyncio
import time

import aiohttp
import numpy as np
import yaml

from vdki import dataset
from vdki.comfy import ComfyClient, comfy_server, viewport_to_photo


def build_prompt(cfg: dict, rng: np.random.Generator) -> tuple[str, dict]:
    choice = {k: str(rng.choice(v)) for k, v in cfg["variables"].items()}
    return cfg["template"].format(**choice).strip(), choice


async def run(args: argparse.Namespace, cfg: dict, address: str) -> None:
    src, out = dataset.viewport_dir(args.run), dataset.photo_dir(args.run)
    ids = dataset.list_ids(src)[: args.limit]
    todo = [sid for sid in ids if not dataset.photo_files(args.run, sid)["image"].exists()]
    print(f"{len(ids)} viewports, {len(ids) - len(todo)} already done, {len(todo)} to generate", flush=True)
    dataset.write_json(out / "run.json", {"prompts": cfg})
    g = cfg["generation"]

    async with aiohttp.ClientSession() as s:
        client = ComfyClient(s, address, verbose=args.verbose)
        for i, sid in enumerate(todo, 1):
            rng = np.random.default_rng([cfg["seed"], int(sid)])
            prompt, choice = build_prompt(cfg, rng)
            seed = int(rng.integers(2**31))
            t0 = time.time()
            png = await viewport_to_photo(client, dataset.viewport_files(args.run, sid)["rgb"], prompt, seed,
                                          steps=g["steps"], megapixels=g["megapixels"],
                                          ref_megapixels=g["ref_megapixels"], unet=g["unet"])
            files = dataset.photo_files(args.run, sid)
            files["image"].write_bytes(png)
            dataset.write_json(files["meta"], {"id": sid, "viewport_run": args.run, "seed": seed, "prompt": prompt,
                                               "variables": choice, "generation": g,
                                               "seconds": round(time.time() - t0, 2)})
            print(f"[{i}/{len(todo)}] {sid}  {time.time() - t0:.1f}s  {choice}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--prompts", default="configs/prompts.yaml")
    p.add_argument("--limit", type=int, help="only the first N viewports")
    p.add_argument("--verbose", action="store_true", help="show sampling steps")
    args = p.parse_args()
    cfg = yaml.safe_load(open(args.prompts))
    with comfy_server(cfg["comfy_dir"], cfg["address"]) as address:
        asyncio.run(run(args, cfg, address))


if __name__ == "__main__":
    main()
