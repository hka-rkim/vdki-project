"""Fast MuJoCo background compositing for a viewport run (~0.08 s/image, 0.00 px keypoint shift).

# Perspective-matched Poly Haven industrial halls (default: matches Filament's env + random yaw/hall mix):
uv run --extra data-generation vdki-composite-photos --run pilot05 --out pilot05_comp

# Or mix with custom 2D factory/lab background photos:
uv run --extra data-generation vdki-composite-photos --run pilot05 --bg-dir data/backgrounds --flat-prob 0.5
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from vdki import dataset
from vdki.data_generation.environment import CACHE as HDRI_CACHE
from vdki.data_generation.image_generation.compositing import (
    BackgroundPool,
    CompositeConfig,
    composite_viewport,
    list_cached_panoramas,
)


def _composite_one(
    sid: str,
    *,
    run_name: str,
    out_name: str,
    seed: int,
    backgrounds: BackgroundPool,
    config: CompositeConfig,
    overwrite: bool,
) -> tuple[str, float, dict[str, str | float]]:
    vf = dataset.viewport_files(run_name, sid)
    pf = dataset.photo_files(out_name, sid)
    if not overwrite and pf["image"].exists() and pf["meta"].exists():
        return sid, 0.0, {"type": "skipped"}

    vmeta = dataset.read_json(vf["meta"])
    rng = np.random.default_rng([seed, int(sid)])
    vp_rgb = np.asarray(Image.open(vf["rgb"]).convert("RGB"))
    mask = np.asarray(Image.open(vf["mask"])) > 0
    mount = np.asarray(Image.open(vf["mount_mask"])) > 0 if vf["mount_mask"].exists() else None
    depth = np.load(vf["depth"]) if vf["depth"].exists() else None

    t0 = time.time()
    bg_rgb, bg_info = backgrounds.sample(vmeta["camera"], vmeta.get("render", {}).get("env"), rng)
    comp = composite_viewport(vp_rgb, mask, mount, depth, bg_rgb, config, rng=rng)
    pf["image"].parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(comp).save(pf["image"])
    elapsed = round(time.time() - t0, 3)
    dataset.write_json(
        pf["meta"],
        {
            "id": sid,
            "viewport_run": run_name,
            "mode": "mujoco_composite",
            "background": bg_info,
            "seconds": elapsed,
        },
    )
    return sid, elapsed, bg_info


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="viewport run under data/viewports/")
    p.add_argument("--out", help="output folder under data/photos/ (default: <run>_comp)")
    p.add_argument(
        "--config", default="configs/sim.yaml", help="sim config whose render.envs curates the panorama pool"
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--match-env-prob",
        type=float,
        default=0.5,
        help="probability of using the exact panorama that lit Filament (0 deg yaw = matched IBL)",
    )
    p.add_argument("--bg-dir", type=Path, help="optional folder of 2D real/empty background photos")
    p.add_argument(
        "--flat-prob",
        type=float,
        default=0.5,
        help="probability of using a flat 2D background from --bg-dir when provided",
    )
    p.add_argument("--shadow", type=float, default=0.85, help="floor shadow transfer strength (0..1)")
    p.add_argument("--harmonize", type=float, default=0.28, help="ambient lighting/tint harmonization (0..1)")
    p.add_argument("--noise", type=float, default=2.0, help="subtle camera sensor noise std (0..10)")
    p.add_argument("--limit", type=int, help="only process the first N viewports")
    p.add_argument("--overwrite", action="store_true", help="re-composite even if output already exists")
    p.add_argument("--workers", type=int, default=1, help="parallel worker processes (e.g. 8 for large runs)")
    args = p.parse_args()

    out_name = args.out or f"{args.run}_comp"
    panos = list_cached_panoramas(HDRI_CACHE)
    if args.config and Path(args.config).exists():
        allowed = set(yaml.safe_load(Path(args.config).read_text()).get("render", {}).get("envs", []))
        if allowed:
            curated = [p for p in panos if p.stem in allowed]
            if curated:
                panos = curated
    if not panos:
        raise RuntimeError(f"No cached .jpg panoramas found in {HDRI_CACHE}")

    flat_bgs: list[Path] = []
    if args.bg_dir and args.bg_dir.exists():
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
            flat_bgs.extend(sorted(args.bg_dir.rglob(ext)))

    src_dir = dataset.viewport_dir(args.run)
    out_dir = dataset.photo_dir(out_name)
    ids = dataset.list_ids(src_dir)[: args.limit]
    dataset.write_json(
        out_dir / "run.json",
        {
            "mode": "mujoco_composite",
            "viewport_run": args.run,
            "seed": args.seed,
            "panoramas": [p.stem for p in panos],
            "flat_bg_count": len(flat_bgs),
            "shadow": args.shadow,
            "harmonize": args.harmonize,
            "noise": args.noise,
        },
    )

    composite_one = partial(
        _composite_one,
        run_name=args.run,
        out_name=out_name,
        seed=args.seed,
        backgrounds=BackgroundPool(panos, flat_bgs, flat_prob=args.flat_prob, match_env_prob=args.match_env_prob),
        config=CompositeConfig(shadow_strength=args.shadow, harmonize=args.harmonize, noise_std=args.noise),
        overwrite=args.overwrite,
    )
    t_all = time.time()
    if args.workers > 1 and len(ids) > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for idx, (sid, elapsed, bg_info) in enumerate(ex.map(composite_one, ids, chunksize=8), 1):
                if idx % 200 == 0 or idx == len(ids):
                    print(f"[{idx}/{len(ids)}] {sid}  ({elapsed * 1000:.0f} ms)  {bg_info}", flush=True)
    else:
        for idx, sid in enumerate(ids, 1):
            _, elapsed, bg_info = composite_one(sid)
            if idx % 10 == 0 or idx == len(ids):
                print(f"[{idx}/{len(ids)}] {sid}  ({elapsed * 1000:.0f} ms)  {bg_info}", flush=True)

    total = time.time() - t_all
    print(
        f"Done: {len(ids)} composited images in {total:.2f}s "
        f"({total / max(len(ids), 1) * 1000:.0f} ms/img) -> {out_dir}"
    )


if __name__ == "__main__":
    main()
