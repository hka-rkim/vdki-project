"""Step 1: render robot viewports + labels with MuJoCo.

    uv run scripts/render_viewports.py --config configs/sim.yaml --run run01

Writes data/viewports/<run>/ (see vdki.dataset). Sample ids are global over all robots,
so a run can mix robots. Rendering is deterministic for a given config + seed.
"""

import argparse
import os

os.environ.setdefault("MUJOCO_GL", "egl")  # headless OpenGL; must be set before importing mujoco

import numpy as np
import yaml
from PIL import Image

from vdki import dataset
from vdki.sim import ViewportRenderer, load_robot, sample_camera, sample_joints


def good_view(mask: np.ndarray, kp: np.ndarray, cfg: dict) -> bool:
    """Robot fills a sensible part of the frame, is not cut off, and all keypoints are in the image."""
    frac = mask.mean()
    border = np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]]).mean()
    return cfg["min_fill"] <= frac <= cfg["max_fill"] and border <= cfg["max_border"] and kp[:, 2].all()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/sim.yaml")
    p.add_argument("--run", required=True)
    p.add_argument("--per-robot", type=int, help="override samples_per_robot from the config")
    args = p.parse_args()

    cfg = yaml.safe_load(open(args.config))
    n_per_robot = args.per_robot or cfg["samples_per_robot"]
    w, h = cfg["image"]["width"], cfg["image"]["height"]
    out = dataset.viewport_dir(args.run)
    dataset.write_json(out / "run.json", {"config": cfg, "samples_per_robot": n_per_robot})

    index = 0
    for robot_name, description in cfg["robots"].items():
        robot = load_robot(robot_name, description, w, h)
        renderer = ViewportRenderer(robot, w, h)
        rng = np.random.default_rng([cfg["seed"], sum(map(ord, robot_name))])
        print(f"{robot_name}: {len(robot.joint_ids)} joints {robot.joint_names}", flush=True)
        for _ in range(n_per_robot):
            index += 1
            sid = dataset.sample_id(index)
            found = None  # (q, viewport) of the last collision-free attempt
            for attempt in range(cfg["max_attempts"]):
                q = sample_joints(rng, robot, cfg["joint_margin"])
                robot.set_joints(q)
                if robot.in_collision():  # arm in the floor or in itself: physically impossible
                    continue
                found = q, renderer.render(sample_camera(rng, robot, cfg["camera"]))
                if good_view(found[1].mask, found[1].keypoints, cfg["checks"]):
                    break
            else:
                if found is None:
                    print(f"  {sid}: only colliding poses in {cfg['max_attempts']} attempts, skipped", flush=True)
                    continue
                print(f"  {sid}: no good view after {cfg['max_attempts']} attempts, keeping the last one", flush=True)
            q, vp = found

            files = dataset.viewport_files(args.run, sid)
            Image.fromarray(vp.rgb).save(files["rgb"])
            Image.fromarray(vp.mask.astype(np.uint8) * 255).save(files["mask"])
            np.save(files["depth"], vp.depth)
            ys, xs = np.nonzero(vp.mask)
            dataset.write_json(files["meta"], {
                "id": sid,
                "robot": robot_name,
                "description": description,
                "joint_names": robot.joint_names,
                "joint_angles_rad": q.tolist(),
                "keypoint_names": robot.keypoint_names,
                "keypoints_px": vp.keypoints[:, :2].round(2).tolist(),
                "bbox_xyxy": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] if len(xs) else None,
                "camera": vp.camera,
                "attempts": attempt + 1,
            })
            print(f"  {sid} ({robot_name})", flush=True)


if __name__ == "__main__":
    main()
