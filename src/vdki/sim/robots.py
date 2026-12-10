"""Load robots from robot_descriptions into a neutral, viewport-like MuJoCo scene."""

import importlib
from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass
class Robot:
    name: str
    model: mujoco.MjModel
    data: mujoco.MjData
    joint_ids: list[int]          # arm joints we sample (hinge joints)
    joint_names: list[str]
    joint_ranges: np.ndarray      # (n, 2) radians
    floor_geom: int
    keypoint_names: list[str]     # base, one per arm joint, tool

    def set_joints(self, q: np.ndarray) -> None:
        self.data.qpos[:] = self.model.qpos0
        self.data.qpos[[self.model.jnt_qposadr[j] for j in self.joint_ids]] = q
        mujoco.mj_forward(self.model, self.data)

    def keypoints_3d(self) -> np.ndarray:
        """World positions (n, 3): robot base, every arm joint axis anchor, tool (last arm body)."""
        base = self.data.xpos[self.model.jnt_bodyid[self.joint_ids[0]]]
        joints = self.data.xanchor[self.joint_ids]
        tool = self.data.xpos[self.model.jnt_bodyid[self.joint_ids[-1]]]
        return np.vstack([base, joints, tool])

    def in_collision(self, tolerance: float = 1e-3) -> bool:
        """True if the current pose penetrates the floor or itself (call after set_joints).
        Floor contact of the base link and of the first link (which only turns about the vertical
        axis) is allowed: their collision shapes often reach slightly below the floor."""
        first_body = self.model.jnt_bodyid[self.joint_ids[0]]
        allowed_on_floor = (0, self.model.body_parentid[first_body], first_body)
        for c in self.data.contact[: self.data.ncon]:
            if c.dist > -tolerance:
                continue
            g1, g2 = c.geom1, c.geom2
            if self.floor_geom in (g1, g2):
                other = g2 if g1 == self.floor_geom else g1
                if self.model.geom_bodyid[other] in allowed_on_floor:
                    continue
            return True
        return False

    def robot_geoms(self) -> np.ndarray:
        """Ids of all visible geoms that belong to the robot (everything except the floor)."""
        return np.array([g for g in range(self.model.ngeom) if g != self.floor_geom])


def _add_viewport_scene(spec: mujoco.MjSpec, width: int, height: int) -> None:
    """Grey grid floor, soft light and a plain background, roughly like a DCC viewport."""
    spec.add_texture(name="vdki_grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     width=512, height=512, rgb1=[0.52, 0.52, 0.52], rgb2=[0.52, 0.52, 0.52],
                     mark=mujoco.mjtMark.mjMARK_EDGE, markrgb=[0.42, 0.42, 0.42])
    spec.add_texture(name="vdki_sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     width=256, height=256, rgb1=[0.62, 0.62, 0.62], rgb2=[0.45, 0.45, 0.45])
    mat = spec.add_material(name="vdki_grid", texrepeat=[1, 1], texuniform=True, reflectance=0.0)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "vdki_grid"
    spec.worldbody.add_geom(name="vdki_floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], material="vdki_grid")
    spec.worldbody.add_light(name="vdki_key", pos=[1.5, -1.5, 3.0], dir=[-0.4, 0.4, -1.0], castshadow=True,
                             diffuse=[0.7, 0.7, 0.7])
    spec.worldbody.add_light(name="vdki_fill", pos=[-2.0, 2.0, 2.5], dir=[0.5, -0.5, -1.0], castshadow=False,
                             diffuse=[0.3, 0.3, 0.3])
    spec.visual.global_.offwidth = width
    spec.visual.global_.offheight = height
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    spec.visual.headlight.diffuse = [0.3, 0.3, 0.3]
    spec.visual.quality.shadowsize = 4096


def load_robot(name: str, description: str, width: int, height: int) -> Robot:
    """`description` is a robot_descriptions module with an MJCF, e.g. "ur5e_mj_description"."""
    desc = importlib.import_module(f"robot_descriptions.{description}")
    spec = mujoco.MjSpec.from_file(desc.MJCF_PATH)
    _add_viewport_scene(spec, width, height)
    model = spec.compile()
    data = mujoco.MjData(model)
    joint_ids = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in joint_ids]
    ranges = np.array([model.jnt_range[j] if model.jnt_limited[j] else (-np.pi, np.pi) for j in joint_ids])
    floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "vdki_floor")
    robot = Robot(name, model, data, joint_ids, names, ranges, floor, ["base", *names, "tool"])
    robot.set_joints(np.clip(np.zeros(len(joint_ids)), ranges[:, 0], ranges[:, 1]))
    return robot
