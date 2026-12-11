"""Step 2: turn the viewports of a run into realistic photos with ComfyUI / FLUX 3 Klein.

    uv run scripts/generate_photos.py --run run01 --prompts configs/prompts.yaml

Uses a running ComfyUI server or starts (and afterwards stops) one from `comfy_dir`.
Samples that already have a photo are skipped, so an interrupted run can simply be restarted.
With --redo-rejected, photos that scripts/check_photos.py rejected are generated again with a new seed.
"""

import argparse
import asyncio
import time

import tempfile
from pathlib import Path

import aiohttp
import numpy as np
import yaml
from PIL import Image

from vdki import dataset
from vdki.comfy import (ComfyClient, canny_control, comfy_server, denoise_map, noise_background, output_size,
                        viewport_to_photo, viewport_to_photo_flux2, viewport_to_photo_zimage)


MAKERS = {"fanuc": "FANUC", "kuka": "KUKA", "abb": "ABB", "ur": "Universal Robots", "yaskawa": "Yaskawa Motoman",
          "comau": "Comau", "staubli": "Staubli", "mecademic": "Mecademic", "addverb": "Addverb",
          "standardbots": "Standard Bots", "franka": "Franka Robotics"}


def colour_name(rgb: np.ndarray) -> str:
    """Name of an rgb colour (0..1): hue ranges for saturated colours, brightness for greys."""
    import colorsys
    h, sat, v = colorsys.rgb_to_hsv(*rgb)
    if sat > 0.35 and v > 0.2:
        for name, upper in (("red", 0.04), ("orange", 0.11), ("yellow", 0.19), ("green", 0.45), ("blue", 0.72),
                            ("purple", 0.92), ("red", 1.01)):
            if h < upper:
                return name
    return "white" if v > 0.75 else "light grey" if v > 0.5 else "dark grey" if v > 0.2 else "black"


def robot_description(robot: str, rgb: Image.Image, mask: np.ndarray) -> str:
    """e.g. "yellow FANUC": maker from the config name, colour of the robot's main paint (median of the saturated
    pixels if they cover a quarter of the robot, else the median of all robot pixels)."""
    prefix = next((k for k in sorted(MAKERS, key=len, reverse=True) if robot.startswith(k)), robot.split("_")[0])
    px = np.asarray(rgb.convert("RGB"), float)[mask] / 255
    sat = px.max(1) - px.min(1)
    main = np.median(px[sat > 0.3], 0) if (sat > 0.3).mean() > 0.25 else np.median(px, 0)
    return f"{colour_name(main)} {MAKERS.get(prefix, prefix)}"


def load_config(path: str) -> dict:
    """YAML config; `extends: other.yaml` (relative to this file) provides defaults for missing top-level keys."""
    cfg = yaml.safe_load(open(path))
    if "extends" in cfg:
        base = load_config(str(Path(path).parent / cfg.pop("extends")))
        cfg = {**base, **cfg}
    return cfg


def view_angle_text(elevation_deg: float | None) -> str:
    """Natural camera pitch description matching MuJoCo's camera elevation (negative = looking down)."""
    if elevation_deg is None:
        return "Eye-level camera perspective."
    if elevation_deg < -28.0:
        return "High-angle top-down photograph looking steeply down at the floor; only the floor is visible, no horizon or distant walls."
    if elevation_deg < -12.0:
        return "Slightly elevated camera angle looking gently downward at the robot on the floor, with the horizon in the upper third of the frame."
    if elevation_deg <= 5.0:
        return "Eye-level photograph with a horizontal camera perspective and the horizon near the middle of the frame."
    return "Low-angle photograph looking slightly upward at the robot against the tall factory hall."


def _is_small_robot(vmeta: dict) -> bool:
    if vmeta.get("mount", {}).get("type") == "table":
        return True
    if "reach" in vmeta:
        return float(vmeta["reach"]) <= 1.4
    name = str(vmeta.get("robot", "")).lower()
    return any(k in name for k in ("ur3", "ur5", "ur10", "ur16", "meca500", "irb120", "irb1200", "crb15000",
                                   "lrmate", "crx", "er4", "racer", "tx2_60", "gp7", "gp12", "nex4", "syncro5",
                                   "franka", "lbr_iiwa"))


def build_prompt(cfg: dict, rng: np.random.Generator, mount: str, robot: str = "",
                 elevation_deg: float | None = None, tool: str = "none",
                 is_small: bool = False) -> tuple[str, dict]:
    """Fill the template: random entries of cfg["variables"], mount/tool text matching the viewport."""
    vars_cfg = cfg["variables"]
    choice = {k: str(rng.choice(v)) for k, v in vars_cfg.items() if k not in ("setting_cobot", "setting_big")}
    if "setting" not in choice and ("setting_cobot" in vars_cfg or "setting_big" in vars_cfg):
        cobot_list = vars_cfg.get("setting_cobot") or vars_cfg.get("setting_big")
        big_list = vars_cfg.get("setting_big") or vars_cfg.get("setting_cobot")
        # 80% domain-matched setting (cobot vs big industrial hall), 20% cross-domain for generalization
        use_cobot = (rng.random() < 0.80) if is_small else (rng.random() < 0.20)
        choice["setting"] = str(rng.choice(cobot_list if use_cobot else big_list))
    choice["mount"] = str(rng.choice(cfg["mount"][mount]))
    if "{tool}" in cfg["template"]:
        tool_cfg = cfg.get("tool", {})
        tkey = tool if tool in tool_cfg else ("none" if tool == "none" else "gripper")
        choice["tool"] = str(rng.choice(tool_cfg[tkey])) if tkey in tool_cfg else ""
    if "{robot}" in cfg["template"]:
        choice["robot"] = robot
    if "{view_angle}" in cfg["template"]:
        choice["view_angle"] = view_angle_text(elevation_deg)
    return " ".join(cfg["template"].format(**choice).split()), choice


async def run(args: argparse.Namespace, cfg: dict, address: str) -> None:
    src, out = dataset.viewport_dir(args.run), dataset.photo_dir(args.photos)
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
    todo = [sid for sid in ids if needed(sid)]
    print(f"{len(ids)} viewports, {len(ids) - len(todo)} already done, {len(todo)} to generate", flush=True)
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
            prompt, choice = build_prompt(cfg, rng, vmeta.get("mount", {}).get("type", "floor"),
                                          robot_description(vmeta["robot"], rgb, mask),
                                          vmeta.get("camera_sampling", {}).get("elevation_deg"),
                                          tool=vmeta.get("tool", {}).get("type", "none"),
                                          is_small=_is_small_robot(vmeta))
            seed = int(rng.integers(2**31))
            retries = g.get("retry_denoise", [])
            denoise = g.get("denoise", 1.0) if attempt == 0 else retries[min(attempt, len(retries)) - 1] if retries \
                else g.get("denoise", 1.0)
            t0 = time.time()
            tmp = Path(tempfile.gettempdir())
            init = None
            if denoise < 1.0 and g.get("init", "viewport") == "noise":   # img2img start without the grey viewport
                init = tmp / f"vdki_init_{sid}.png"
                noise_background(rgb, keep, rng, tight=g.get("tight_init", False)).save(init)
            if g.get("backend", "flux_klein") == "zimage":
                width, height = output_size(vf["rgb"], g["megapixels"])
                control = tmp / f"vdki_control_{sid}.png"
                canny_control(rgb, keep).resize((width, height), Image.NEAREST).save(control)
                png = await viewport_to_photo_zimage(client, control, prompt, seed, width, height,
                                                     {**g, "denoise": denoise}, init=init)
            else:
                dmap = None
                if g.get("robot_denoise") is not None:   # differential diffusion: background new, robot re-textured
                    dmap = tmp / f"vdki_dmap_{sid}.png"
                    denoise_map(mask, g["robot_denoise"], mount, g.get("mount_denoise"),
                                feather=g.get("feather", 6), erode_robot=g.get("erode_robot", True)).save(dmap)
                if g.get("backend") == "flux2":
                    png = await viewport_to_photo_flux2(client, vf["rgb"], prompt, seed, {**g, "denoise": denoise},
                                                        init=init, denoise_map_file=dmap)
                else:
                    png = await viewport_to_photo(client, vf["rgb"], prompt, seed,
                                                  steps=g["steps"], megapixels=g["megapixels"],
                                                  ref_megapixels=g["ref_megapixels"], unet=g["unet"],
                                                  denoise=denoise, init=init, denoise_map_file=dmap)
            files["image"].write_bytes(png)
            files["check"].unlink(missing_ok=True)   # the old check belonged to the previous photo
            dataset.write_json(files["meta"], {"id": sid, "viewport_run": args.run, "attempt": attempt, "seed": seed,
                                               "denoise": denoise, "init": g.get("init", "viewport") if denoise < 1 else None,
                                               "prompt": prompt,
                                               "variables": choice, "generation": g,
                                               "seconds": round(time.time() - t0, 2)})
            print(f"[{i}/{len(todo)}] {sid}  attempt {attempt}  denoise {denoise}  {time.time() - t0:.1f}s  "
                  f"{choice['setting'][:50]}", flush=True)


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
