"""Random joint configurations, robot mounts and camera poses (ranges come from configs/sim.yaml)."""

import math

import mujoco
import numpy as np
from numpy.typing import NDArray

from vdki.data_generation.simulation.config import (
    CameraSettings,
    JointSettings,
    MountSettings,
    ToolSettings,
)
from vdki.data_generation.simulation.robots.robot import Robot
from vdki.dataset.models import CameraSampling, Mount, Tool

from .robots.robot import SEVEN_AXIS

DEFAULT_FOVY = 45.0


def _bounds(interval: list[float]) -> tuple[float, float]:
    """Require a lower and upper bound in YAML sampling intervals."""
    low, high = interval
    if low > high:
        raise ValueError(f"Invalid sampling interval {interval}")
    return low, high


def joint_limits(robot: Robot, cfg: JointSettings) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Joint limits clipped to +-max_abs (turning a wrist by more than 180 deg looks the same in the image,
    and makes the angle label ambiguous) and kept `margin` (fraction of the range) away from the stops."""
    lo = np.maximum(robot.joint_ranges[:, 0], -cfg["max_abs"])
    hi = np.minimum(robot.joint_ranges[:, 1], cfg["max_abs"])
    pad = (hi - lo) * cfg["margin"]
    return lo + pad, hi - pad


def sample_joints(rng: np.random.Generator, robot: Robot, cfg: JointSettings) -> tuple[NDArray[np.float64], str]:
    """Joint angles and the mode they came from.
    "typical" (probability cfg["typical_fraction"]): poses like in production -- shoulder/elbow from the middle
      part of their range, wrist roll joints (J4, J6) and wrist bend (J5) only moderately turned.
    "free": uniform over the (clipped) limits, so the model also knows unusual poses."""
    lo, hi = joint_limits(robot, cfg)
    if rng.random() >= cfg["typical_fraction"]:
        return rng.uniform(lo, hi), "free"
    t = cfg["typical"]
    lo_t, hi_t = lo.copy(), hi.copy()
    # 6-axis: pitch=(J2,J3,J5), roll=(J4,J6); 7-axis (Panda/iiwa): pitch=(J2,J4,J6), roll=(J3,J5,J7)
    pitch_idx = (1, 3, 5) if len(lo) >= SEVEN_AXIS else (1, 2, 4)
    roll_idx = (2, 4, 6) if len(lo) >= SEVEN_AXIS else (3, 5)
    for j in pitch_idx:
        if j < len(lo):
            c, half = (lo[j] + hi[j]) / 2, (hi[j] - lo[j]) / 2 * t["central"]
            lo_t[j], hi_t[j] = c - half, c + half
    for j in roll_idx:
        if j < len(lo):
            lo_t[j], hi_t[j] = max(lo[j], -t["wrist_roll"]), min(hi[j], t["wrist_roll"])
    return rng.uniform(lo_t, hi_t), "typical"


def sample_mount(rng: np.random.Generator, robot: Robot, cfg: MountSettings) -> Mount:
    """What the robot stands on: floor, base plate, stepped rectangular/cylindrical pedestal, or (small robots)
    an industrial aluminum-profile workbench. Small robots (reach <= table.max_reach) use `small_weights`."""
    is_small = robot.reach <= cfg["table"]["max_reach"]
    if is_small and "small_weights" in cfg:
        kinds = dict(cfg["small_weights"])
    elif not is_small and "big_weights" in cfg:
        kinds = dict(cfg["big_weights"])
    else:
        kinds = dict(cfg["weights"])
        if not is_small:
            kinds.pop("table", None)
        elif cfg.get("no_floor_for_small", False):
            kinds.pop("floor", None)
    names = list(kinds)
    p = np.array([kinds[k] for k in names], dtype=float)
    kind = str(rng.choice(names, p=p / p.sum()))
    rgb = [float(c) for c in cfg["colours"][rng.integers(len(cfg["colours"]))]]
    f = robot.footprint
    if kind == "floor":
        return {"type": "floor"}
    if kind == "plate":
        c = cfg["plate"]
        return {
            "type": "plate",
            "height": float(rng.uniform(*_bounds(c["height"]))),
            "rgb": rgb,
            "half_xy": (f * rng.uniform(*_bounds(c["scale"]), size=2)).tolist(),
        }
    if kind == "pedestal":
        c = cfg["pedestal"]
        h = rng.uniform(*_bounds(c["height"])) * min(1.0, max(0.45, robot.reach / 1.5))
        return {
            "type": "pedestal",
            "height": float(h),
            "rgb": rgb,
            "half_xy": (f * rng.uniform(*_bounds(c["scale"]), size=2)).tolist(),
        }
    if kind == "pedestal_round":
        c = cfg.get("pedestal_round", cfg["pedestal"])
        h = rng.uniform(*_bounds(c["height"])) * min(1.0, max(0.55, robot.reach / 1.5))
        r = float(f * rng.uniform(*_bounds(c["scale"])))
        return {"type": "pedestal_round", "height": float(h), "radius": r, "rgb": rgb}
    c = cfg["table"]
    half = np.array([rng.uniform(*_bounds(c["half_x"])), rng.uniform(*_bounds(c["half_y"]))])
    offset = rng.uniform(-1, 1, 2) * np.maximum(half - f - 0.04, 0)  # robot somewhere on the workbench
    return {
        "type": "table",
        "height": float(rng.uniform(*_bounds(c["height"]))),
        "thickness": float(c["thickness"]),
        "half_xy": half.tolist(),
        "offset_xy": offset.tolist(),
        "rgb": rgb,
    }


def sample_tool(rng: np.random.Generator, robot: Robot, cfg: ToolSettings | None) -> Tool:
    """Sample an optional flange gripper / end-effector (real SimReady CAD grippers or procedural tools)."""
    if robot.has_builtin_tool:
        return {"type": "builtin"}
    if not cfg:
        return {"type": "none"}
    is_small = robot.reach <= float(cfg.get("small_max_reach", 1.4))
    if is_small and "small_weights" in cfg:
        weights = cfg["small_weights"]
    elif not is_small and "big_weights" in cfg:
        weights = cfg["big_weights"]
    else:
        weights = cfg.get("weights", {})
    if not weights:
        return {"type": "none"}
    names = list(weights)
    p = np.array([weights[k] for k in names], dtype=float)
    kind = str(rng.choice(names, p=p / p.sum()))
    if kind == "none":
        return {"type": "none"}
    cad = cfg.get("cad", {})
    if kind in cad:
        return {
            "type": kind,
            "source": cad[kind],
            "roll_rad": round(float(rng.uniform(-math.pi, math.pi)), 4),
        }
    scale = float(np.clip(robot.reach * rng.uniform(0.065, 0.095), 0.045, 0.16))
    colours = cfg.get("colours", [[0.18, 0.20, 0.23], [0.28, 0.30, 0.33], [0.12, 0.12, 0.14], [0.16, 0.26, 0.42]])
    rgb = [float(c) for c in colours[rng.integers(len(colours))]]
    out: Tool = {"type": kind, "scale": round(scale, 4), "rgb": rgb}
    if kind == "parallel_gripper":
        out["opening"] = round(float(rng.uniform(0.25, 0.50)), 3)
    return out


def sample_camera(
    rng: np.random.Generator, robot: Robot, cfg: CameraSettings
) -> tuple[mujoco.MjvCamera, CameraSampling]:
    """Free camera looking at the robot, plus a description of how it was chosen.
    Two modes:
      "eye"   (probability cfg["eye_fraction"]): a person or tripod camera at `eye_height` metres above the
              floor -- big robots are therefore seen from below, small ones from level or slightly above;
              on a pedestal or table the camera is often below the robot base.
      "angle": elevation drawn directly from cfg["elevation"] (fixed cell / ceiling cameras, some from below).
    The vertical field of view varies (wide angle close up ... tele from far away); the distance is scaled so
    the robot keeps a similar size in the frame."""
    geoms = robot.robot_geoms()
    pts = robot.data.geom_xpos[geoms]
    center = (pts.min(0) + pts.max(0)) / 2
    size = max(np.linalg.norm(pts.max(0) - pts.min(0)), 0.3)
    floor_z = -robot.mount.get("height", 0.0)

    fovy = float(rng.uniform(*_bounds(cfg["fovy"])))
    robot.model.vis.global_.fovy = fovy
    zoom = math.tan(math.radians(DEFAULT_FOVY / 2)) / math.tan(math.radians(fovy / 2))

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = center + rng.uniform(-1, 1, 3) * cfg["lookat_jitter"] * size
    cam.azimuth = rng.uniform(*_bounds(cfg["azimuth"]))
    cam.distance = rng.uniform(*_bounds(cfg["distance"])) * size * zoom
    mode = "eye" if rng.random() < cfg["eye_fraction"] else "angle"
    if mode == "eye":
        eye_z = floor_z + rng.uniform(*_bounds(cfg["eye_height"]))
        s = np.clip((eye_z - cam.lookat[2]) / cam.distance, -1, 1)
        elevation = -math.degrees(math.asin(s))  # MuJoCo: negative elevation = camera above, looking down
    else:
        elevation = rng.uniform(*_bounds(cfg["elevation"]))
    lo_el, hi_el = cfg["elevation_clip"]
    if cfg.get("horizon_in_frame", False):
        # Keep the horizon inside the upper portion of the frame so diffusion outpainting matches room perspective.
        lo_el = max(lo_el, -0.42 * fovy)
    elevation = float(np.clip(elevation, lo_el, hi_el))
    cam.elevation = elevation
    # keep the camera at realistic tripod/human height above the floor (never ankle-height under a base plate)
    min_eye = float(cfg.get("min_eye_height", 0.8))
    eye = cam.lookat[2] - cam.distance * math.sin(math.radians(elevation))
    if eye < floor_z + min_eye:
        cam.elevation = -math.degrees(math.asin(np.clip((floor_z + min_eye - cam.lookat[2]) / cam.distance, -1, 1)))
    info: CameraSampling = {
        "mode": mode,
        "fovy_deg": fovy,
        "elevation_deg": float(cam.elevation),
        "height_above_floor": float(cam.lookat[2] - cam.distance * math.sin(math.radians(cam.elevation)) - floor_z),
    }
    return cam, info
