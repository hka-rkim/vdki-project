"""Step 1: render robot viewports + labels with MuJoCo.

    uv run --extra data-generation scripts/render_viewports.py --config configs/sim.yaml --run run_01

Writes data/viewports/<run>/ (see vdki.dataset). Sample ids are global over all robots,
so a run can mix robots. Rendering is deterministic for a given config + seed.
By default (`--balanced`), poses are sampled uniformly across all 9 non-ambiguous
(elbow, wrist) class combinations so every class (including "Ellbogen OBEN" and "Nichts davon")
is evenly represented. Pass `--unbalanced` to draw unconstrained random poses instead.
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")  # headless OpenGL; must be set before importing mujoco

import numpy as np
import yaml
from numpy.typing import NDArray
from PIL import Image

from vdki import dataset
from vdki.data_generation.simulation import (
    Robot,
    ViewportRenderer,
    load_robot,
    sample_camera,
    sample_joints,
    sample_mount,
    sample_tool,
)
from vdki.data_generation.simulation.config import (
    JointSettings,
    RenderSettings,
    RobotDescription,
    SimulationConfig,
)
from vdki.dataset.labels import ALL_CLASS_COMBOS, label_pose
from vdki.dataset.models import PoseLabels, Tool

SMALL_BATCH_SIZE = 10


def good_view(mask: NDArray[np.bool_], kp: NDArray[np.float64], cfg: dict[str, float]) -> bool:
    """Robot fills a sensible part of the frame, is not cut off, and all keypoints are in the image."""
    frac = mask.mean()
    border = np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]]).mean()
    return bool(cfg["min_fill"] <= frac <= cfg["max_fill"] and border <= cfg["max_border"] and kp[:, 2].all())


def sample_valid_pose(
    rng: np.random.Generator,
    robot: Robot,
    joints_cfg: JointSettings,
    target_class: tuple[str, str] | None,
    max_pose_attempts: int = 4000,
) -> tuple[NDArray[np.float64], str, PoseLabels] | None:
    """Find a collision-free pose (cheap, no rendering). If `target_class` is set, matches that exact
    non-ambiguous (elbow, wrist) class combination."""
    jcfg = joints_cfg.copy()
    if target_class is not None:
        # Mix typical and wider free poses so less common combinations (e.g. elbow=down, none) are found rapidly
        jcfg["typical_fraction"] = min(float(jcfg.get("typical_fraction", 0.8)), 0.5)
    min_h = float(jcfg.get("min_tool_height", 0.0))
    fallback = None
    for _ in range(max_pose_attempts):
        q, pose_mode = sample_joints(rng, robot, jcfg)
        robot.set_joints(q)
        if robot.in_collision():
            continue
        if robot.tool_height() < min_h:
            continue
        kp3 = robot.keypoints_3d()
        pl = label_pose(kp3, forearm_end_3d=robot.forearm_end_3d(), flange_dir_3d=robot.flange_axis_3d())
        if target_class is None:
            return q, pose_mode, pl
        if not pl["ambiguous"] and (pl["elbow"], pl["wrist"]) == target_class:
            return q, pose_mode, pl
        if fallback is None and (pl["elbow"], pl["wrist"]) == target_class:
            fallback = (q.copy(), pose_mode, pl)
    if fallback is not None:
        robot.set_joints(fallback[0])
        return fallback
    return None


def _sample_lighting(look_cfg: RenderSettings, seed: int, robot_name: str) -> RenderSettings | None:
    look = None
    if look_cfg["engine"] == "filament":
        env_rng = np.random.default_rng([seed, sum(map(ord, robot_name)), 1])
        look = look_cfg.copy()
        look.pop("engine", None)
        look.pop("envs", None)
        look["env"] = str(env_rng.choice(look_cfg["envs"]))
    return look


def _render_robot_job(
    job: tuple[str, str | RobotDescription, int, int, SimulationConfig, str, bool, bool, bool, int | None],
) -> tuple[str, int, int]:
    """Render all samples for one robot (safe to run in a worker process)."""
    (
        robot_name,
        description,
        start_index,
        n_per_robot,
        cfg,
        run_name,
        balanced,
        use_tools,
        overwrite,
        lp_threads,
    ) = job
    if lp_threads:
        os.environ["LP_NUM_THREADS"] = str(lp_threads)
    w, h = cfg["image"]["width"], cfg["image"]["height"]
    look_cfg: RenderSettings = cfg.get("render", RenderSettings(engine="classic"))

    # Skip loading this robot entirely if all its samples are already on disk
    if not overwrite and all(
        dataset.viewport_files(run_name, dataset.sample_id(start_index + s + 1))["meta"].exists()
        and dataset.viewport_files(run_name, dataset.sample_id(start_index + s + 1))["rgb"].exists()
        for s in range(n_per_robot)
    ):
        print(f"{robot_name}: all {n_per_robot} samples already done, skipping", flush=True)
        return robot_name, n_per_robot, 0

    look = _sample_lighting(look_cfg, cfg["seed"], robot_name)
    cad_tools = cfg.get("tool", {}).get("cad") if use_tools else None
    robot = load_robot(robot_name, description, w, h, look, cad_tools=cad_tools)
    renderer = ViewportRenderer(robot, w, h)
    print(
        f"{robot_name}: {len(robot.joint_ids)} joints (reach={robot.reach:.2f}m, offset_wrist={robot.offset_wrist})",
        flush=True,
    )

    done = skipped = 0
    for sample_i in range(n_per_robot):
        index = start_index + sample_i + 1
        sid = dataset.sample_id(index)
        files = dataset.viewport_files(run_name, sid)
        if not overwrite and files["meta"].exists() and files["rgb"].exists():
            done += 1
            continue

        rng = np.random.default_rng([cfg["seed"], sum(map(ord, robot_name)), sample_i])
        target_class = ALL_CLASS_COMBOS[(index - 1) % len(ALL_CLASS_COMBOS)] if balanced else None
        robot.set_mount(sample_mount(rng, robot, cfg["mount"]))
        tool: Tool = sample_tool(rng, robot, cfg.get("tool")) if use_tools else {"type": "none"}
        robot.set_tool(tool)

        found = None
        max_view_tries = min(int(cfg.get("max_attempts", 300)), 40)
        for attempt in range(max_view_tries):
            pose = sample_valid_pose(rng, robot, cfg["joints"], target_class)
            if pose is None:
                pose = sample_valid_pose(rng, robot, cfg["joints"], None, max_pose_attempts=300)
            if pose is None:
                continue
            q, pose_mode, pl = pose
            for cam_try in range(4):
                cam, cam_info = sample_camera(rng, robot, cfg["camera"])
                vp = renderer.render(cam)
                found = (q, pose_mode, pl, cam_info, vp, attempt * 4 + cam_try + 1)
                if good_view(vp.mask, vp.keypoints, cfg["checks"]):
                    break
            if found is not None and good_view(found[4].mask, found[4].keypoints, cfg["checks"]):
                break
        if found is None:
            print(f"  {sid}: only colliding poses, skipped", flush=True)
            skipped += 1
            continue
        q, pose_mode, pl, cam_info, vp, attempts_used = found

        Image.fromarray(vp.rgb).save(files["rgb"])
        Image.fromarray(vp.mask.astype(np.uint8) * 255).save(files["mask"])
        Image.fromarray(vp.mount_mask.astype(np.uint8) * 255).save(files["mount_mask"])
        np.save(files["depth"], vp.depth)
        ys, xs = np.nonzero(vp.mask)
        kp3 = robot.keypoints_3d()
        f_end3 = robot.forearm_end_3d()
        dataset.write_json(
            files["meta"],
            {
                "id": sid,
                "robot": robot_name,
                "reach": round(robot.reach, 3),
                "description": description,
                "joint_names": robot.joint_names,
                "joint_angles_rad": q.tolist(),
                "keypoint_names": robot.keypoint_names,
                "keypoints_px": vp.keypoints[:, :2].round(2).tolist(),
                "keypoints_3d": kp3.round(5).tolist(),
                "forearm_end_3d": f_end3.round(5).tolist(),
                "flange_axis_3d": robot.flange_axis_3d().round(5).tolist(),
                "offset_wrist": robot.offset_wrist,
                "pose_labels": pl,
                "target_class": list(target_class) if target_class else None,
                "bbox_xyxy": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] if len(xs) else None,
                "camera": vp.camera,
                "camera_sampling": cam_info,
                "pose_mode": pose_mode,
                "mount": robot.mount,
                "tool": robot.tool,
                "render": {"engine": look_cfg["engine"], **({"env": look["env"]} if look else {})},
                "attempts": attempts_used,
            },
        )
        done += 1
        if n_per_robot <= SMALL_BATCH_SIZE or (sample_i + 1) % 15 == 0 or (sample_i + 1) == n_per_robot:
            print(
                f"  {sid} ({robot_name} {sample_i + 1}/{n_per_robot})  mount={robot.mount['type']:14s} "
                f"tool={robot.tool['type']:16s}  cls=({pl['elbow']},{pl['wrist']})",
                flush=True,
            )
    return robot_name, done, skipped


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/sim.yaml")
    p.add_argument("--run", required=True)
    p.add_argument("--per-robot", type=int, help="override samples_per_robot from the config")
    p.add_argument("--robots", help="comma-separated subset of the config's robots, e.g. for a pilot run")
    p.add_argument("--unbalanced", action="store_true", help="disable class-balanced (elbow, wrist) pose sampling")
    p.add_argument("--no-tools", action="store_true", help="disable flange grippers/tools")
    p.add_argument("--overwrite", action="store_true", help="re-render samples even if already present on disk")
    p.add_argument("--workers", type=int, default=1, help="parallel robot worker processes (e.g. 4 on multi-core CPU)")
    args = p.parse_args()

    cfg: SimulationConfig = yaml.safe_load(Path(args.config).read_text())
    if args.robots:
        names = args.robots.split(",")
        unknown = [n for n in names if n not in cfg["robots"]]
        if unknown:
            p.error(f"unknown robots: {unknown}")
        cfg["robots"] = {n: cfg["robots"][n] for n in names}
    n_per_robot = args.per_robot or cfg["samples_per_robot"]
    balanced = not args.unbalanced
    out = dataset.viewport_dir(args.run)
    dataset.write_json(
        out / "run.json",
        {
            "config": cfg,
            "samples_per_robot": n_per_robot,
            "balanced": balanced,
            "tools": not args.no_tools,
        },
    )

    lp_threads = max(2, (os.cpu_count() or 8) // max(args.workers, 1)) if args.workers > 1 else None
    jobs = [
        (
            robot_name,
            description,
            i * n_per_robot,
            n_per_robot,
            cfg,
            args.run,
            balanced,
            not args.no_tools,
            args.overwrite,
            lp_threads,
        )
        for i, (robot_name, description) in enumerate(cfg["robots"].items())
    ]

    total_done = total_skipped = 0
    if args.workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for _rname, done, skipped in ex.map(_render_robot_job, jobs):
                total_done += done
                total_skipped += skipped
    else:
        for job in jobs:
            _, done, skipped = _render_robot_job(job)
            total_done += done
            total_skipped += skipped
    print(f"Finished {args.run}: {total_done} viewports rendered, {total_skipped} skipped -> {out}", flush=True)


if __name__ == "__main__":
    main()
