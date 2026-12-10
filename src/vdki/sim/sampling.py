"""Random joint configurations and camera poses."""

import mujoco
import numpy as np

from vdki.sim.robots import Robot


def sample_joints(rng: np.random.Generator, robot: Robot, margin: float = 0.05) -> np.ndarray:
    """Uniform joint angles inside the joint limits, `margin` (fraction of range) away from each limit."""
    lo, hi = robot.joint_ranges[:, 0], robot.joint_ranges[:, 1]
    pad = (hi - lo) * margin
    return rng.uniform(lo + pad, hi - pad)


def sample_camera(rng: np.random.Generator, robot: Robot, cfg: dict) -> mujoco.MjvCamera:
    """Free camera looking at the robot. `cfg` ranges: azimuth, elevation (deg, negative = from above),
    distance (multiples of the robot's current size), lookat_jitter (fraction of size)."""
    geoms = robot.robot_geoms()
    pts = robot.data.geom_xpos[geoms]
    center = (pts.min(0) + pts.max(0)) / 2
    size = max(np.linalg.norm(pts.max(0) - pts.min(0)), 0.3)

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = center + rng.uniform(-1, 1, 3) * cfg["lookat_jitter"] * size
    cam.azimuth = rng.uniform(*cfg["azimuth"])
    cam.elevation = rng.uniform(*cfg["elevation"])
    cam.distance = rng.uniform(*cfg["distance"]) * size
    return cam
