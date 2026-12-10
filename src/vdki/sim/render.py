"""Render RGB, robot mask, depth and 2D keypoints from one camera."""

from dataclasses import dataclass

import mujoco
import numpy as np

from vdki.sim.robots import Robot


@dataclass
class Viewport:
    rgb: np.ndarray        # (H, W, 3) uint8
    mask: np.ndarray       # (H, W) bool, True = robot
    depth: np.ndarray      # (H, W) float32, metres along the view axis
    keypoints: np.ndarray  # (K, 3): u, v in pixels, visible-in-frame flag
    camera: dict           # pose + intrinsics, JSON-serialisable


class ViewportRenderer:
    def __init__(self, robot: Robot, width: int, height: int):
        self.robot = robot
        self.width, self.height = width, height
        self.r = mujoco.Renderer(robot.model, height, width)
        self.robot_geoms = robot.robot_geoms()

    def render(self, cam: mujoco.MjvCamera) -> Viewport:
        m, d, r = self.robot.model, self.robot.data, self.r
        r.update_scene(d, cam)
        rgb = r.render().copy()
        camera = self._camera_params()

        r.enable_depth_rendering()
        depth = r.render().astype(np.float32)
        r.disable_depth_rendering()

        r.enable_segmentation_rendering()
        seg = r.render()
        r.disable_segmentation_rendering()
        mask = (seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM) & np.isin(seg[..., 0], self.robot_geoms)

        keypoints = self.project(self.robot.keypoints_3d(), camera)
        return Viewport(rgb, mask, depth, keypoints, camera)

    def _camera_params(self) -> dict:
        c = self.r.scene.camera[0]
        # MuJoCo leaves frustum_width = 0 for free cameras, meaning "derive it from the aspect ratio"
        half_width = c.frustum_width or (c.frustum_top - c.frustum_bottom) / 2 * self.width / self.height
        return {
            "pos": np.asarray(c.pos).tolist(), "forward": np.asarray(c.forward).tolist(), "up": np.asarray(c.up).tolist(),
            "frustum": {"center": c.frustum_center, "width": half_width, "bottom": c.frustum_bottom,
                        "top": c.frustum_top, "near": c.frustum_near},
            "fovy_deg": float(self.robot.model.vis.global_.fovy),
            "image_size": [self.width, self.height],
        }

    def project(self, pts: np.ndarray, camera: dict) -> np.ndarray:
        """World points -> pixel coordinates (u right, v down) using MuJoCo's own OpenGL frustum."""
        pos, fwd, up = (np.array(camera[k]) for k in ("pos", "forward", "up"))
        right = np.cross(fwd, up)
        f = camera["frustum"]
        rel = pts - pos
        z = rel @ fwd
        xn, yn = f["near"] * (rel @ right) / z, f["near"] * (rel @ up) / z
        u = (xn - (f["center"] - f["width"])) / (2 * f["width"]) * self.width
        v = (f["top"] - yn) / (f["top"] - f["bottom"]) * self.height
        inside = (z > 0) & (u >= 0) & (u < self.width) & (v >= 0) & (v < self.height)
        return np.stack([u, v, inside.astype(float)], axis=1)
