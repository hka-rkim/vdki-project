"""Robot kinematics, collision checks and attachment placement."""

from collections.abc import Sequence
from dataclasses import dataclass, field

import mujoco
import numpy as np
from numpy.typing import NDArray

from vdki.data_generation.simulation.config import (
    Lighting,
)
from vdki.dataset.models import Mount, Tool

PARALLEL_THRESHOLD = 0.9
SEVEN_AXIS = 7
MAX_VISUAL_GROUP = 2

SEMANTIC_KEYPOINTS = ["base", "shoulder", "elbow", "wrist", "flange_tip"]


@dataclass
class Robot:
    name: str
    model: mujoco.MjModel
    data: mujoco.MjData
    joint_ids: list[int]  # arm joints we sample (hinge joints)
    joint_names: list[str]
    joint_ranges: NDArray[np.float64]  # (n, 2) radians
    floor_geom: int
    keypoint_names: list[str]  # unified semantic keypoints across all 6-axis robots
    flange_body: int = 0  # body carrying the flange tip
    flange_local: NDArray[np.float64] = field(
        default_factory=lambda: np.zeros(3)
    )  # flange_tip in flange_body's local frame
    flange_axis_local: NDArray[np.float64] = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))
    offset_wrist: bool = False  # True for UR/StandardBots-style cobots where J4 (wrist_1) is the forearm end
    mimics: list[tuple[int, int, float, float]] = field(default_factory=list)  # (joint, master, offset, multiplier)
    scene_geoms: set[int] = field(default_factory=set)  # floor + mount geoms (not part of the robot mask)
    tool_geoms: set[int] = field(default_factory=set)  # all procedural + CAD gripper geoms
    proc_tool_geoms: set[int] = field(default_factory=set)
    active_tool_geoms: set[int] = field(default_factory=set)
    cad_tool_geoms: dict[str, set[int]] = field(default_factory=dict)
    cad_tool_bodies: dict[str, int] = field(default_factory=dict)  # tool name -> mocap id
    cad_tool_lengths: dict[str, float] = field(default_factory=dict)
    has_builtin_tool: bool = False  # True for robots with an integral gripper (e.g. Franka Panda)
    footprint: float = 0.2  # half width of the robot base (m), sizes pedestals and plates
    look: Lighting | None = None  # Filament look (see _add_filament_look); None: classic OpenGL viewport
    reach: float = 1.0  # length of the kinematic chain base -> tool (m)
    mount: Mount = field(default_factory=lambda: Mount(type="floor"))
    tool: Tool = field(default_factory=lambda: Tool(type="none"))

    def set_mount(self, mount: Mount) -> None:
        """Put the robot on the floor, a base plate, a stepped rectangular/cylindrical pedestal, or an industrial
        aluminum-profile workbench (see sampling.sample_mount). The robot stays at the origin; floor and mount parts
        are mocap bodies moved and resized underneath it."""
        m, d = self.model, self.data
        top = mount.get("height", 0.0)
        d.mocap_pos[m.body_mocapid[m.geom_bodyid[self.floor_geom]]] = [0, 0, -top]

        def place_box(
            name: str, pos: Sequence[float], half: Sequence[float], rgb: Sequence[float], contact: bool = True
        ) -> None:
            g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
            d.mocap_pos[m.body_mocapid[m.geom_bodyid[g]]] = pos
            d.mocap_quat[m.body_mocapid[m.geom_bodyid[g]]] = [1, 0, 0, 0]
            m.geom_size[g], m.geom_rgba[g] = half, [*rgb, 1.0]
            m.geom_rbound[g] = float(np.linalg.norm(half))
            m.geom_aabb[g] = [0, 0, 0, *half]
            m.geom_contype[g] = m.geom_conaffinity[g] = int(contact)
            b = m.geom_bodyid[g]
            m.body_contype[b] = m.body_conaffinity[b] = int(contact)

        def place_cyl(
            name: str, pos: Sequence[float], radius: float, half_h: float, rgb: Sequence[float], contact: bool = True
        ) -> None:
            g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
            d.mocap_pos[m.body_mocapid[m.geom_bodyid[g]]] = pos
            d.mocap_quat[m.body_mocapid[m.geom_bodyid[g]]] = [1, 0, 0, 0]
            m.geom_size[g], m.geom_rgba[g] = [radius, half_h, 0.0], [*rgb, 1.0]
            m.geom_rbound[g] = float(np.hypot(radius, half_h))
            m.geom_aabb[g] = [0, 0, 0, radius, radius, half_h]
            m.geom_contype[g] = m.geom_conaffinity[g] = int(contact)
            b = m.geom_bodyid[g]
            m.body_contype[b] = m.body_conaffinity[b] = int(contact)

        for name in MOUNT_BOX_GEOMS:
            place_box(name, [0, 0, -top - 0.05], [1e-3, 1e-3, 1e-3], [0.5, 0.5, 0.5], contact=False)
        for name in MOUNT_CYL_GEOMS:
            place_cyl(name, [0, 0, -top - 0.05], 1e-3, 1e-3, [0.5, 0.5, 0.5], contact=False)

        kind, rgb = mount["type"], mount.get("rgb", [0.45, 0.47, 0.50])
        dark_rgb = [max(0.06, c * 0.62) for c in rgb]
        if kind == "plate":
            hx, hy = mount["half_xy"]
            h_p = max(0.004, (top - 0.001) / 2)
            place_box("vdki_plate", [0, 0, -h_p], [hx, hy, h_p], rgb)
        elif kind == "pedestal":
            hx, hy = mount["half_xy"]
            fl_h = min(0.03, top * 0.12)
            shaft_h = max(0.01, (top - 2 * fl_h) / 2)
            bot_h = max(0.004, (fl_h - 0.001) / 2)
            place_box("vdki_ped_bot", [0, 0, -top + 0.001 + bot_h], [hx + 0.055, hy + 0.055, bot_h], dark_rgb)
            place_box("vdki_pedestal", [0, 0, -fl_h - shaft_h], [hx, hy, shaft_h], rgb)
            place_box("vdki_ped_top", [0, 0, -fl_h / 2], [hx + 0.02, hy + 0.02, fl_h / 2], dark_rgb)
        elif kind == "pedestal_round":
            r_body = float(mount["radius"])
            fl_h = min(0.035, top * 0.12)
            shaft_h = max(0.01, (top - 2 * fl_h) / 2)
            bot_h = max(0.004, (fl_h - 0.001) / 2)
            place_cyl("vdki_cyl_bot", [0, 0, -top + 0.001 + bot_h], r_body * 1.24, bot_h, dark_rgb)
            place_cyl("vdki_cyl_body", [0, 0, -fl_h - shaft_h], r_body, shaft_h, rgb)
            place_cyl("vdki_cyl_top", [0, 0, -fl_h / 2], r_body * 1.12, fl_h / 2, dark_rgb)
        elif kind == "table":
            hx, hy, t = *mount["half_xy"], mount["thickness"]
            ox, oy = mount["offset_xy"]
            alu = [0.70, 0.72, 0.75]
            riser_h = 0.014
            place_cyl(
                "vdki_table_riser",
                [0, 0, -riser_h / 2],
                self.footprint * 1.15,
                riser_h / 2,
                dark_rgb,
                contact=False,
            )
            place_box("vdki_table_top", [ox, oy, -riser_h - t / 2], [hx, hy, t / 2], rgb)
            leg = 0.025
            leg_span = max(0.10, top - riser_h - t - 0.001)
            leg_h = leg_span / 2
            leg_z = -riser_h - t - leg_h
            for i, (sx, sy) in enumerate([(-1, -1), (-1, 1), (1, -1), (1, 1)]):
                place_box(
                    f"vdki_table_leg{i}",
                    [ox + sx * (hx - leg - 0.02), oy + sy * (hy - leg - 0.02), leg_z],
                    [leg, leg, leg_h],
                    alu,
                )
            rail = 0.02
            rail_z = -top + min(0.18, leg_span * 0.35)
            dx, dy = max(0.05, hx - leg - 0.02), max(0.05, hy - leg - 0.02)
            place_box("vdki_table_rail0", [ox, oy - dy, rail_z], [dx, rail, rail], alu)
            place_box("vdki_table_rail1", [ox, oy + dy, rail_z], [dx, rail, rail], alu)
            place_box("vdki_table_rail2", [ox - dx, oy, rail_z], [rail, dy, rail], alu)
            place_box("vdki_table_rail3", [ox + dx, oy, rail_z], [rail, dy, rail], alu)
        self.mount = mount
        mujoco.mj_forward(m, d)
        self._update_tool_pose()

    def set_tool(self, tool: Tool) -> None:
        """Attach an optional procedural end-effector / gripper to the flange (see sampling.sample_tool).
        Moves rigidly with the flange on every set_joints() call and is included in the robot mask when active."""
        self.tool = tool.copy()
        self._update_tool_pose()

    def _flange_frame(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Flange origin and rotation in world space. Local +z points outward."""
        r_body = self.data.xmat[self.flange_body].reshape(3, 3)
        origin = r_body @ self.flange_local + self.data.xpos[self.flange_body]
        z_ax = r_body @ self.flange_axis_local
        z_ax = z_ax / max(float(np.linalg.norm(z_ax)), 1e-8)
        ref = r_body[:, 0] if abs(float(np.dot(z_ax, r_body[:, 0]))) < PARALLEL_THRESHOLD else r_body[:, 1]
        x_ax = np.cross(ref, z_ax)
        x_ax = x_ax / max(float(np.linalg.norm(x_ax)), 1e-8)
        y_ax = np.cross(z_ax, x_ax)
        return origin, np.column_stack([x_ax, y_ax, z_ax])

    def _update_tool_pose(self) -> None:
        m, d = self.model, self.data
        top = self.mount.get("height", 0.0)
        origin, r_fl = self._flange_frame()
        q_fl = np.zeros(4)
        mujoco.mju_mat2Quat(q_fl, np.ascontiguousarray(r_fl).reshape(-1))

        def hide_all() -> None:
            for name in TOOL_BOX_GEOMS:
                g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
                d.mocap_pos[m.body_mocapid[m.geom_bodyid[g]]] = [0, 0, -top - 20.0]
                m.geom_size[g] = [1e-4, 1e-4, 1e-4]
            for name in TOOL_CYL_GEOMS:
                g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
                d.mocap_pos[m.body_mocapid[m.geom_bodyid[g]]] = [0, 0, -top - 20.0]
                m.geom_size[g] = [1e-4, 1e-4, 0.0]
            for mid in self.cad_tool_bodies.values():
                d.mocap_pos[mid] = [0, 0, -top - 20.0]
                d.mocap_quat[mid] = [1, 0, 0, 0]

        active: set[int] = set()

        def put_box(name: str, local_pos: Sequence[float], half: Sequence[float], rgb: Sequence[float]) -> None:
            g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
            mid = m.body_mocapid[m.geom_bodyid[g]]
            d.mocap_pos[mid] = origin + r_fl @ np.asarray(local_pos, float)
            d.mocap_quat[mid] = q_fl
            m.geom_size[g], m.geom_rgba[g] = half, [*rgb, 1.0]
            m.geom_rbound[g] = float(np.linalg.norm(half))
            m.geom_aabb[g] = [0, 0, 0, *half]
            active.add(g)

        def put_cyl(name: str, local_pos: Sequence[float], radius: float, half_h: float, rgb: Sequence[float]) -> None:
            g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
            mid = m.body_mocapid[m.geom_bodyid[g]]
            d.mocap_pos[mid] = origin + r_fl @ np.asarray(local_pos, float)
            d.mocap_quat[mid] = q_fl
            m.geom_size[g], m.geom_rgba[g] = [radius, half_h, 0.0], [*rgb, 1.0]
            m.geom_rbound[g] = float(np.hypot(radius, half_h))
            m.geom_aabb[g] = [0, 0, 0, radius, radius, half_h]
            active.add(g)

        hide_all()
        kind = self.tool.get("type", "none")
        if kind in self.cad_tool_bodies:
            roll = float(self.tool.get("roll_rad", 0.0))
            c, s_r = float(np.cos(roll)), float(np.sin(roll))
            rz = np.array([[c, -s_r, 0.0], [s_r, c, 0.0], [0.0, 0.0, 1.0]])
            r_tool = r_fl @ rz
            q_tool = np.zeros(4)
            mujoco.mju_mat2Quat(q_tool, np.ascontiguousarray(r_tool).reshape(-1))
            mid = self.cad_tool_bodies[kind]
            d.mocap_pos[mid] = origin
            d.mocap_quat[mid] = q_tool
            active.update(self.cad_tool_geoms[kind])
        elif kind not in ("none", "builtin"):
            s = float(self.tool.get("scale", 0.09))
            body_rgb = self.tool.get("rgb", [0.18, 0.20, 0.23])
            metal = [0.72, 0.75, 0.78]
            rubber = [0.10, 0.10, 0.11]
            if kind == "parallel_gripper":
                gap = float(self.tool.get("opening", 0.45)) * s
                put_cyl("vdki_tool_cyl0", [0, 0, 0.14 * s], 0.34 * s, 0.14 * s, metal)
                put_box("vdki_tool_box0", [0, 0, 0.52 * s], [0.58 * s, 0.26 * s, 0.26 * s], body_rgb)
                put_box("vdki_tool_box1", [-gap, 0, 1.08 * s], [0.09 * s, 0.16 * s, 0.34 * s], metal)
                put_box("vdki_tool_box2", [+gap, 0, 1.08 * s], [0.09 * s, 0.16 * s, 0.34 * s], metal)
            elif kind == "suction_spider":
                put_cyl("vdki_tool_cyl0", [0, 0, 0.22 * s], 0.32 * s, 0.22 * s, body_rgb)
                put_box("vdki_tool_box0", [0, 0, 0.50 * s], [1.15 * s, 0.14 * s, 0.10 * s], metal)
                put_box("vdki_tool_box1", [0, 0, 0.50 * s], [0.14 * s, 0.85 * s, 0.10 * s], metal)
                put_cyl("vdki_tool_cyl1", [-0.90 * s, 0, 0.78 * s], 0.24 * s, 0.22 * s, rubber)
                put_box("vdki_tool_box2", [+0.90 * s, 0, 0.78 * s], [0.22 * s, 0.22 * s, 0.22 * s], rubber)
            elif kind == "welding_spindle":
                put_cyl("vdki_tool_cyl0", [0, 0, 0.48 * s], 0.36 * s, 0.48 * s, body_rgb)
                put_cyl("vdki_tool_cyl1", [0, 0, 1.22 * s], 0.14 * s, 0.30 * s, metal)
                put_box(
                    "vdki_tool_box0",
                    [0.25 * s, 0, 0.36 * s],
                    [0.18 * s, 0.14 * s, 0.28 * s],
                    [0.25, 0.27, 0.30],
                )
        self.active_tool_geoms = active
        mujoco.mj_forward(m, d)

    def tool_tip_height(self) -> float:
        """Height of the outermost tool point (or flange tip if no tool) above z = 0."""
        origin, r_fl = self._flange_frame()
        kind = self.tool.get("type", "none")
        if kind in ("none", "builtin"):
            if self.has_builtin_tool:
                tip = origin + r_fl @ np.array([0.0, 0.0, 0.12])
                return float(min(origin[2], tip[2]))
            return float(origin[2])
        if kind in self.cad_tool_lengths:
            length = self.cad_tool_lengths[kind]
        else:
            length = 1.5 * float(self.tool.get("scale", 0.09))
        tip = origin + r_fl @ np.array([0.0, 0.0, length])
        return float(min(origin[2], tip[2]))

    def set_joints(self, q: NDArray[np.float64]) -> None:
        qpos, adr = self.data.qpos, self.model.jnt_qposadr
        qpos[:] = self.model.qpos0
        qpos[[adr[j] for j in self.joint_ids]] = q
        for j, master, offset, mult in self.mimics:
            qpos[adr[j]] = offset + mult * qpos[adr[master]]
        mujoco.mj_forward(self.model, self.data)
        if self.tool.get("type", "none") not in ("none", "builtin"):
            self._update_tool_pose()

    def flange_tip_3d(self) -> NDArray[np.float64]:
        """World position (3,) of the flange face center (always moves rigidly with the last arm link)."""
        r = self.data.xmat[self.flange_body].reshape(3, 3)
        return r @ self.flange_local + self.data.xpos[self.flange_body]

    def flange_axis_3d(self) -> NDArray[np.float64]:
        """Outward unit vector (3,) normal to the flange face (matches gripper centerline even on cranked wrists)."""
        r = self.data.xmat[self.flange_body].reshape(3, 3)
        v = r @ self.flange_axis_local
        return v / max(float(np.linalg.norm(v)), 1e-8)

    def forearm_end_3d(self) -> NDArray[np.float64]:
        """World position (3,) of the physical forearm end: J4 (wrist_1) on offset-wrist 6-axis cobots,
        J6 on 7-axis cobots, J5 (wrist) on spherical-wrist 6-axis robots."""
        if len(self.joint_ids) >= SEVEN_AXIS:
            return self.data.xanchor[self.joint_ids[5]].copy()
        j = self.joint_ids[3] if self.offset_wrist else self.joint_ids[4]
        return self.data.xanchor[j].copy()

    def keypoints_3d(self) -> NDArray[np.float64]:
        """Five unified semantic world keypoints (5, 3) shared across 6-axis and 7-axis robots:
        0: base       robot foot center on the mount plane (z = 0)
        1: shoulder   J2 joint axis anchor
        2: elbow      J3 (6-axis) or J4 (7-axis) joint axis anchor
        3: wrist      J5 (6-axis) or J6 (7-axis) joint axis anchor
        4: flange_tip flange face center along the last joint axis
        """
        if len(self.joint_ids) >= SEVEN_AXIS:
            j1, j2, j_elbow, j_wrist = (self.data.xanchor[self.joint_ids[i]] for i in (0, 1, 3, 5))
        else:
            j1, j2, j_elbow, j_wrist = (self.data.xanchor[self.joint_ids[i]] for i in (0, 1, 2, 4))
        base = np.array([j1[0], j1[1], 0.0])
        return np.vstack([base, j2, j_elbow, j_wrist, self.flange_tip_3d()])

    def in_collision(self, tolerance: float = 1e-3) -> bool:
        """True if the current pose penetrates the floor, the mount or itself (call after set_joints).
        Floor/mount contact of the base link and of the first link (which only turns about the vertical
        axis) is allowed: their collision shapes often reach slightly below the floor.
        Ignored as well: links at most two joints apart (MuJoCo only filters parent/child, and not even that when
        the parent is welded to the world; convex collision hulls of compact wrists, e.g. link_4/link_6, always
        overlap) and passive linkage parts driven by mimic joints (cylinders, parallel bars)."""
        m = self.model
        first_body = m.jnt_bodyid[self.joint_ids[0]]
        allowed_on_floor = (0, m.body_parentid[first_body], first_body)
        passive = {m.jnt_bodyid[j] for j, *_ in self.mimics}
        for c in self.data.contact[: self.data.ncon]:
            if c.dist > -tolerance:
                continue
            g1, g2 = c.geom1, c.geom2
            if g1 in self.scene_geoms or g2 in self.scene_geoms:
                if g1 in self.scene_geoms and g2 in self.scene_geoms:
                    continue
                other = g2 if g1 in self.scene_geoms else g1
                if m.geom_bodyid[other] in allowed_on_floor:
                    continue
                return True
            b1, b2 = m.geom_bodyid[g1], m.geom_bodyid[g2]
            if b1 in passive or b2 in passive or self._near(b1, b2) or self._near(b2, b1):
                continue
            return True
        return False

    def _near(self, body: int, other: int, levels: int = 2) -> bool:
        """True if `other` is the parent or grandparent of `body`."""
        for _ in range(levels):
            body = self.model.body_parentid[body]
            if body == other:
                return True
        return False

    def robot_geoms(self) -> NDArray[np.int64]:
        """Visible robot and tool geom IDs, excluding the floor, mount and hidden tools."""
        exclude = self.scene_geoms | (self.tool_geoms - self.active_tool_geoms)
        return np.array([g for g in range(self.model.ngeom) if g not in exclude])

    def tool_height(self) -> float:
        """Height of the flange tip (and attached tool tip if any) above the robot base origin."""
        return self.tool_tip_height()


MOUNT_BOX_GEOMS = [
    "vdki_plate",
    "vdki_pedestal",
    "vdki_ped_bot",
    "vdki_ped_top",
    "vdki_table_top",
    *[f"vdki_table_leg{i}" for i in range(4)],
    *[f"vdki_table_rail{i}" for i in range(4)],
]
MOUNT_CYL_GEOMS = ["vdki_cyl_body", "vdki_cyl_bot", "vdki_cyl_top", "vdki_table_riser"]
MOUNT_GEOMS = MOUNT_BOX_GEOMS + MOUNT_CYL_GEOMS

TOOL_BOX_GEOMS = ["vdki_tool_box0", "vdki_tool_box1", "vdki_tool_box2"]
TOOL_CYL_GEOMS = ["vdki_tool_cyl0", "vdki_tool_cyl1"]
TOOL_GEOMS = TOOL_BOX_GEOMS + TOOL_CYL_GEOMS
