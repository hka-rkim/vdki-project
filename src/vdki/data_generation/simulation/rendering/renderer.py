"""Render RGB, robot mask, depth and 2D keypoints from one camera."""

from dataclasses import dataclass

import mujoco
import numpy as np
from numpy.typing import NDArray

from vdki.data_generation.simulation.robots.robot import Robot
from vdki.dataset.models import Camera


@dataclass
class Viewport:
    rgb: NDArray[np.uint8]  # (H, W, 3) uint8
    mask: NDArray[np.bool_]  # (H, W) bool, True = robot
    mount_mask: NDArray[np.bool_]  # (H, W) bool, True = pedestal / plate / table the robot stands on
    depth: NDArray[np.float32]  # (H, W) float32, metres along the view axis
    keypoints: NDArray[np.float64]  # (K, 3): u, v in pixels, visible-in-frame flag
    camera: Camera  # pose + intrinsics, JSON-serialisable


class FilamentRGB:
    """Physically based RGB image (MuJoCo's Filament renderer) of the same scene and camera as the classic
    renderer. Labels (mask, depth) still come from the classic renderer; both use MuJoCo's frustum, so the
    geometry is pixel-identical."""

    def __init__(self, robot: Robot, width: int, height: int) -> None:
        from mujoco import mjrf

        self.ctx = mjrf.Context(mjrf.ContextConfig())
        self.robot = robot
        self.pixels = np.empty((height, width, 3), np.uint8)
        self._mount: dict[str, object] | None = None
        self._tool: dict[str, object] | None = None

    def _build(self) -> None:
        """Filament takes the geom sizes once, when the scene is built; mounts & tools are resized per sample."""
        from mujoco.rendering.filament import model_scene, renderer

        self.r = renderer.Renderer(self.ctx)
        self.scene = model_scene.ModelScene(self.ctx, self.robot.model, self.r.scene("scene"))
        self.r.target("rgb", self.pixels)
        self._mount = dict(self.robot.mount)
        self._tool = dict(self.robot.tool)

    def render(self, glcam: mujoco.MjvGLCamera) -> NDArray[np.uint8]:
        from mujoco.rendering.filament import renderer

        if self._mount != self.robot.mount or self._tool != self.robot.tool:
            self._build()
        self.scene.update(self.robot.data)
        self.r.render([renderer.View(scene="scene", target="rgb", camera=glcam)])
        return self.pixels.copy()


class ViewportRenderer:
    def __init__(self, robot: Robot, width: int, height: int) -> None:
        self.robot = robot
        self.width, self.height = width, height
        self.r = mujoco.Renderer(robot.model, height, width)
        self.robot_geoms = robot.robot_geoms()
        self.filament = FilamentRGB(robot, width, height) if robot.look else None

    def render(self, cam: mujoco.MjvCamera) -> Viewport:
        d, r = self.robot.data, self.r
        r.update_scene(d, cam)
        # Classic mono rendering uses the averaged center camera; camera[0] / camera[1] are the left/right stereo eyes
        # (~3.4 cm offset, which shifts close robots by 10-22 px horizontally relative to the classic mask & depth).
        glcam = mujoco.mjv_averageCamera(r.scene.camera[0], r.scene.camera[1])
        rgb = self.filament.render(glcam) if self.filament else r.render().copy()
        camera = self._camera_params(glcam)

        r.enable_depth_rendering()
        depth = r.render().astype(np.float32)
        r.disable_depth_rendering()

        r.enable_segmentation_rendering()
        seg = r.render()
        r.disable_segmentation_rendering()
        is_geom = seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM
        mask = is_geom & np.isin(seg[..., 0], self.robot.robot_geoms())
        mount_ids = [g for g in self.robot.scene_geoms if g != self.robot.floor_geom]
        mount_mask = is_geom & np.isin(seg[..., 0], mount_ids)

        keypoints = self.project(self.robot.keypoints_3d(), camera)
        return Viewport(rgb, mask, mount_mask, depth, keypoints, camera)

    def _camera_params(self, c: mujoco.MjvGLCamera) -> Camera:
        # MuJoCo leaves frustum_width = 0 for free cameras, meaning "derive it from the aspect ratio"
        half_width = c.frustum_width or (c.frustum_top - c.frustum_bottom) / 2 * self.width / self.height
        return {
            "pos": np.asarray(c.pos).tolist(),
            "forward": np.asarray(c.forward).tolist(),
            "up": np.asarray(c.up).tolist(),
            "frustum": {
                "center": c.frustum_center,
                "width": half_width,
                "bottom": c.frustum_bottom,
                "top": c.frustum_top,
                "near": c.frustum_near,
            },
            "fovy_deg": float(self.robot.model.vis.global_.fovy),
            "image_size": [self.width, self.height],
        }

    def project(self, pts: NDArray[np.float64], camera: Camera) -> NDArray[np.float64]:
        """World points -> pixel coordinates (u right, v down) using MuJoCo's own OpenGL frustum."""
        pos, fwd, up = map(np.array, (camera["pos"], camera["forward"], camera["up"]))
        right = np.cross(fwd, up)
        f = camera["frustum"]
        rel = pts - pos
        z = rel @ fwd
        xn, yn = f["near"] * (rel @ right) / z, f["near"] * (rel @ up) / z
        u = (xn - (f["center"] - f["width"])) / (2 * f["width"]) * self.width
        v = (f["top"] - yn) / (f["top"] - f["bottom"]) * self.height
        inside = (z > 0) & (u >= 0) & (u < self.width) & (v >= 0) & (v < self.height)
        return np.stack([u, v, inside.astype(float)], axis=1)
