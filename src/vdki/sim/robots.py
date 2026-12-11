"""Load robots (robot_descriptions MJCF or ROS-Industrial xacro/URDF) into a neutral, viewport-like MuJoCo scene."""

import importlib
from dataclasses import dataclass, field

import mujoco
import numpy as np


SEMANTIC_KEYPOINTS = ["base", "shoulder", "elbow", "wrist", "flange_tip"]


@dataclass
class Robot:
    name: str
    model: mujoco.MjModel
    data: mujoco.MjData
    joint_ids: list[int]          # arm joints we sample (hinge joints)
    joint_names: list[str]
    joint_ranges: np.ndarray      # (n, 2) radians
    floor_geom: int
    keypoint_names: list[str]     # unified semantic keypoints across all 6-axis robots
    flange_body: int = 0          # body carrying the flange tip
    flange_local: np.ndarray = field(default_factory=lambda: np.zeros(3))       # flange_tip in flange_body's local frame
    flange_axis_local: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))
    offset_wrist: bool = False    # True for UR/StandardBots-style cobots where J4 (wrist_1) is the forearm end
    mimics: list[tuple[int, int, float, float]] = field(default_factory=list)  # (joint, master, offset, multiplier)
    scene_geoms: set[int] = field(default_factory=set)  # floor + mount geoms (not part of the robot mask)
    tool_geoms: set[int] = field(default_factory=set)   # all procedural + CAD gripper geoms
    proc_tool_geoms: set[int] = field(default_factory=set)
    active_tool_geoms: set[int] = field(default_factory=set)
    cad_tool_geoms: dict[str, set[int]] = field(default_factory=dict)
    cad_tool_bodies: dict[str, int] = field(default_factory=dict)  # tool name -> mocap id
    cad_tool_lengths: dict[str, float] = field(default_factory=dict)
    has_builtin_tool: bool = False  # True for robots with an integral gripper (e.g. Franka Panda)
    footprint: float = 0.2        # half width of the robot base (m), sizes pedestals and plates
    look: dict | None = None      # Filament look (see _add_filament_look); None: classic OpenGL viewport
    reach: float = 1.0            # length of the kinematic chain base -> tool (m)
    mount: dict = field(default_factory=lambda: {"type": "floor"})
    tool: dict = field(default_factory=lambda: {"type": "none"})

    def set_mount(self, mount: dict) -> None:
        """Put the robot on the floor, a base plate, a stepped rectangular/cylindrical pedestal, or an industrial
        aluminum-profile workbench (see sampling.sample_mount). The robot stays at the origin; floor and mount parts
        are mocap bodies moved and resized underneath it."""
        m, d = self.model, self.data
        top = mount.get("height", 0.0)
        d.mocap_pos[m.body_mocapid[m.geom_bodyid[self.floor_geom]]] = [0, 0, -top]

        def place_box(name, pos, half, rgb, contact=True):
            g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
            d.mocap_pos[m.body_mocapid[m.geom_bodyid[g]]] = pos
            d.mocap_quat[m.body_mocapid[m.geom_bodyid[g]]] = [1, 0, 0, 0]
            m.geom_size[g], m.geom_rgba[g] = half, [*rgb, 1.0]
            m.geom_rbound[g] = float(np.linalg.norm(half))
            m.geom_aabb[g] = [0, 0, 0, *half]
            m.geom_contype[g] = m.geom_conaffinity[g] = int(contact)
            b = m.geom_bodyid[g]
            m.body_contype[b] = m.body_conaffinity[b] = int(contact)

        def place_cyl(name, pos, radius, half_h, rgb, contact=True):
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
            place_cyl("vdki_table_riser", [0, 0, -riser_h / 2], self.footprint * 1.15, riser_h / 2, dark_rgb, contact=False)
            place_box("vdki_table_top", [ox, oy, -riser_h - t / 2], [hx, hy, t / 2], rgb)
            leg = 0.025
            leg_span = max(0.10, top - riser_h - t - 0.001)
            leg_h = leg_span / 2
            leg_z = -riser_h - t - leg_h
            for i, (sx, sy) in enumerate([(-1, -1), (-1, 1), (1, -1), (1, 1)]):
                place_box(f"vdki_table_leg{i}", [ox + sx * (hx - leg - 0.02), oy + sy * (hy - leg - 0.02), leg_z],
                          [leg, leg, leg_h], alu)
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

    def set_tool(self, tool: dict) -> None:
        """Attach an optional procedural end-effector / gripper to the flange (see sampling.sample_tool).
        Moves rigidly with the flange on every set_joints() call and is included in the robot mask when active."""
        self.tool = dict(tool)
        self._update_tool_pose()

    def _flange_frame(self) -> tuple[np.ndarray, np.ndarray]:
        """World (origin, 3x3 rotation matrix) of the flange face, with local +z pointing outward along the flange axis."""
        r_body = self.data.xmat[self.flange_body].reshape(3, 3)
        origin = r_body @ self.flange_local + self.data.xpos[self.flange_body]
        z_ax = r_body @ self.flange_axis_local
        z_ax = z_ax / max(float(np.linalg.norm(z_ax)), 1e-8)
        ref = r_body[:, 0] if abs(float(np.dot(z_ax, r_body[:, 0]))) < 0.9 else r_body[:, 1]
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

        def hide_all():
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

        def put_box(name, local_pos, half, rgb):
            g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
            mid = m.body_mocapid[m.geom_bodyid[g]]
            d.mocap_pos[mid] = origin + r_fl @ np.asarray(local_pos, float)
            d.mocap_quat[mid] = q_fl
            m.geom_size[g], m.geom_rgba[g] = half, [*rgb, 1.0]
            m.geom_rbound[g] = float(np.linalg.norm(half))
            m.geom_aabb[g] = [0, 0, 0, *half]
            active.add(g)

        def put_cyl(name, local_pos, radius, half_h, rgb):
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
                put_box("vdki_tool_box0", [0.25 * s, 0, 0.36 * s], [0.18 * s, 0.14 * s, 0.28 * s], [0.25, 0.27, 0.30])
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

    def set_joints(self, q: np.ndarray) -> None:
        qpos, adr = self.data.qpos, self.model.jnt_qposadr
        qpos[:] = self.model.qpos0
        qpos[[adr[j] for j in self.joint_ids]] = q
        for j, master, offset, mult in self.mimics:
            qpos[adr[j]] = offset + mult * qpos[adr[master]]
        mujoco.mj_forward(self.model, self.data)
        if self.tool.get("type", "none") not in ("none", "builtin"):
            self._update_tool_pose()

    def flange_tip_3d(self) -> np.ndarray:
        """World position (3,) of the flange face center (always moves rigidly with the last arm link)."""
        r = self.data.xmat[self.flange_body].reshape(3, 3)
        return r @ self.flange_local + self.data.xpos[self.flange_body]

    def flange_axis_3d(self) -> np.ndarray:
        """Outward unit vector (3,) normal to the flange face (matches gripper centerline even on cranked wrists)."""
        r = self.data.xmat[self.flange_body].reshape(3, 3)
        v = r @ self.flange_axis_local
        return v / max(float(np.linalg.norm(v)), 1e-8)

    def forearm_end_3d(self) -> np.ndarray:
        """World position (3,) of the physical forearm end: J4 (wrist_1) on offset-wrist 6-axis cobots,
        J6 on 7-axis cobots, J5 (wrist) on spherical-wrist 6-axis robots."""
        if len(self.joint_ids) >= 7:
            return self.data.xanchor[self.joint_ids[5]].copy()
        j = self.joint_ids[3] if self.offset_wrist else self.joint_ids[4]
        return self.data.xanchor[j].copy()

    def keypoints_3d(self) -> np.ndarray:
        """Five unified semantic world keypoints (5, 3) shared across 6-axis and 7-axis robots:
          0: base       robot foot center on the mount plane (z = 0)
          1: shoulder   J2 joint axis anchor
          2: elbow      J3 (6-axis) or J4 (7-axis) joint axis anchor
          3: wrist      J5 (6-axis) or J6 (7-axis) joint axis anchor
          4: flange_tip flange face center along the last joint axis
        """
        if len(self.joint_ids) >= 7:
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

    def robot_geoms(self) -> np.ndarray:
        """Ids of all visible geoms that belong to the robot (plus active flange tool; excludes floor, mount and hidden tools)."""
        exclude = self.scene_geoms | (self.tool_geoms - self.active_tool_geoms)
        return np.array([g for g in range(self.model.ngeom) if g not in exclude])

    def tool_height(self) -> float:
        """Height of the flange tip (and attached tool tip if any) above the robot base origin."""
        return self.tool_tip_height()


MOUNT_BOX_GEOMS = [
    "vdki_plate", "vdki_pedestal", "vdki_ped_bot", "vdki_ped_top",
    "vdki_table_top",
    *[f"vdki_table_leg{i}" for i in range(4)],
    *[f"vdki_table_rail{i}" for i in range(4)],
]
MOUNT_CYL_GEOMS = ["vdki_cyl_body", "vdki_cyl_bot", "vdki_cyl_top", "vdki_table_riser"]
MOUNT_GEOMS = MOUNT_BOX_GEOMS + MOUNT_CYL_GEOMS

TOOL_BOX_GEOMS = ["vdki_tool_box0", "vdki_tool_box1", "vdki_tool_box2"]
TOOL_CYL_GEOMS = ["vdki_tool_cyl0", "vdki_tool_cyl1"]
TOOL_GEOMS = TOOL_BOX_GEOMS + TOOL_CYL_GEOMS


def _add_viewport_scene(spec: mujoco.MjSpec, width: int, height: int) -> None:
    """Grey grid floor, soft light and a plain background, roughly like a DCC viewport."""
    spec.add_texture(name="vdki_grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     width=512, height=512, rgb1=[0.52, 0.52, 0.52], rgb2=[0.52, 0.52, 0.52],
                     mark=mujoco.mjtMark.mjMARK_EDGE, markrgb=[0.42, 0.42, 0.42])
    spec.add_texture(name="vdki_sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     width=256, height=256, rgb1=[0.62, 0.62, 0.62], rgb2=[0.45, 0.45, 0.45])
    mat = spec.add_material(name="vdki_grid", texrepeat=[1, 1], texuniform=True, reflectance=0.0)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "vdki_grid"
    floor = spec.worldbody.add_body(name="vdki_floor", mocap=True)   # moved down under pedestals and tables
    floor.add_geom(name="vdki_floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], material="vdki_grid")
    for name in MOUNT_BOX_GEOMS:
        body = spec.worldbody.add_body(name=name, mocap=True, pos=[0, 0, -0.05])
        body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=[1e-3, 1e-3, 1e-3], contype=0, conaffinity=0)
    for name in MOUNT_CYL_GEOMS:
        body = spec.worldbody.add_body(name=name, mocap=True, pos=[0, 0, -0.05])
        body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[1e-3, 1e-3, 0.0], contype=0, conaffinity=0)
    for name in TOOL_BOX_GEOMS:
        body = spec.worldbody.add_body(name=name, mocap=True, pos=[0, 0, -0.5])
        body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=[1e-4, 1e-4, 1e-4], contype=0, conaffinity=0)
    for name in TOOL_CYL_GEOMS:
        body = spec.worldbody.add_body(name=name, mocap=True, pos=[0, 0, -0.5])
        body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[1e-4, 1e-4, 0.0], contype=0, conaffinity=0)
    spec.worldbody.add_light(name="vdki_key", pos=[1.5, -1.5, 3.0], dir=[-0.4, 0.4, -1.0], castshadow=True,
                             type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
                             diffuse=[0.7, 0.7, 0.7])
    spec.worldbody.add_light(name="vdki_fill", pos=[-2.0, 2.0, 2.5], dir=[0.5, -0.5, -1.0], castshadow=False,
                             type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
                             diffuse=[0.3, 0.3, 0.3])
    spec.visual.global_.offwidth = width
    spec.visual.global_.offheight = height
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    spec.visual.headlight.diffuse = [0.3, 0.3, 0.3]
    spec.visual.quality.shadowsize = 4096
    spec.visual.map.shadowclip = 4.0  # directional shadow frustum vs. model extent; 1.0 gives shadow acne


GITHUB = "github:"
HF = "hf:"


def load_spec(description: str) -> mujoco.MjSpec:
    """`description` is either a robot_descriptions module with an MJCF, e.g. "ur5e_mj_description", or
    "github:<owner>/<repo>/<path>[?arg=value&...]" pointing at a xacro/URDF (see vdki.sim.urdf) or an MJCF (.xml),
    or "hf:<owner>/<dataset>/<path>" pointing at a SimReady USD asset on Hugging Face (see vdki.sim.usd)."""
    if description.startswith(GITHUB):
        from vdki.sim.urdf import load_github
        return load_github(description.removeprefix(GITHUB))
    if description.startswith(HF):
        from vdki.sim.usd import load_hf
        return load_hf(description.removeprefix(HF))
    desc = importlib.import_module(f"robot_descriptions.{description}")
    return mujoco.MjSpec.from_file(desc.MJCF_PATH)


def repaint(model: mujoco.MjModel, rgb: list[float]) -> None:
    """Give the robot's main paint (the saturated colour covering the most mesh triangles) another colour.
    For descriptions whose visual meshes carry no paint (plain STL with a placeholder URDF colour) or a
    wrong one; the colour comes from the maker's own coloured meshes or product photos (configs/sim.yaml)."""
    area: dict[tuple, int] = {}
    for g in range(model.ngeom):
        if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("vdki_"):
            continue
        if model.geom_group[g] > 2 or model.geom_dataid[g] < 0 or model.geom_matid[g] >= 0:
            continue
        key = tuple(np.round(model.geom_rgba[g], 3))
        area[key] = area.get(key, 0) + int(model.mesh_facenum[model.geom_dataid[g]])
    if not area:
        return
    # the paint is the most-used saturated colour if it covers a real share of the robot (>= 20% of faces;
    # prevents tiny orange accent rings on dark robots like StandardBots Thor from stealing the repaint);
    # otherwise fall back to the most-used colour overall.
    total_faces = sum(area.values())
    colourful = {c: a for c, a in area.items() if max(c[:3]) - min(c[:3]) > 0.25 and a >= 0.20 * total_faces}
    main = max(colourful or area, key=(colourful or area).get)
    for g in range(model.ngeom):
        if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("vdki_"):
            continue
        if model.geom_dataid[g] >= 0 and tuple(np.round(model.geom_rgba[g], 3)) == main:
            model.geom_rgba[g, :3] = rgb


def _add_filament_look(spec: mujoco.MjSpec, look: dict) -> None:
    """Physically based lighting for the Filament renderer (the classic renderer ignores all of it): an industrial
    hall panorama as skybox + image-based light, photometric key/fill lights with soft shadows."""
    from vdki.sim.envmap import ensure_envmap
    spec.delete(spec.texture("vdki_sky"))
    spec.add_texture(name="vdki_env", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, cubefiles=ensure_envmap(look["env"]))
    spec.worldbody.add_light(name="vdki_ibl", type=mujoco.mjtLightType.mjLIGHT_IMAGE, texture="vdki_env",
                             intensity=look["ibl_intensity"])
    for light in spec.lights:
        if light.name == "vdki_key":
            light.intensity, light.bulbradius = look["key_intensity"], look["shadow_softness"]
        elif light.name == "vdki_fill":
            light.intensity = look["key_intensity"] * look["fill_ratio"]
    spec.add_material(name="vdki_paint", rgba=[1, 1, 1, 1], roughness=look["roughness"], metallic=0.0)
    spec.add_text(name="filament.shadows.type", data="pcss")


def _apply_paint_material(model: mujoco.MjModel, robot_geoms: np.ndarray, look: dict) -> None:
    """Robot geoms without a material get the PBR paint material (their own rgba stays the colour); materials
    from the description without PBR values get the paint's roughness. Done after repaint(), which only
    recolours geoms without material."""
    paint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, "vdki_paint")
    for g in robot_geoms:
        if model.geom_matid[g] < 0:
            model.geom_matid[g] = paint
    model.mat_roughness[model.mat_roughness < 0] = look["roughness"]
    model.mat_metallic[model.mat_metallic < 0] = 0.0


def _paint_base(model: mujoco.MjModel, joint_ids: list[int], rgb: list[float]) -> None:
    """Recolour visual geoms of the fixed base body (e.g. matte dark KUKA pedestal base under an orange arm)."""
    first = int(model.jnt_bodyid[joint_ids[0]])
    base_body = int(model.body_parentid[first])
    if base_body == 0:
        return
    for g in range(model.ngeom):
        if model.geom_bodyid[g] != base_body or model.geom_group[g] > 2:
            continue
        if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("vdki_"):
            continue
        model.geom_rgba[g, :3] = rgb


def _inspect_and_ground_spec(spec: mujoco.MjSpec) -> float:
    """Auto-ground robots whose URDF/USD authored base_link above/below z = 0 (e.g. FANUC CRX-10iA at +0.75 m)
    and return a fast rest-pose reach estimate for CAD gripper scaling."""
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    followers = {int(m.eq_obj1id[e]) for e in range(m.neq) if m.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT}
    jids = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and j not in followers]
    if jids:
        first = int(m.jnt_bodyid[jids[0]])
        base_bodies = {0, int(m.body_parentid[first])}
        zmin = float("inf")
        for g in range(m.ngeom):
            if m.geom_bodyid[g] not in base_bodies or m.geom_group[g] > 2 or m.geom_dataid[g] < 0:
                continue
            if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("vdki_"):
                continue
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
                w = v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
                zmin = min(zmin, float(w[:, 2].min()))
        if np.isfinite(zmin) and abs(zmin) > 0.02:
            b = spec.worldbody.first_body()
            while b is not None:
                if not (b.name or "").startswith("vdki_"):
                    pos = np.array(b.pos, dtype=float)
                    pos[2] -= zmin
                    b.pos = pos.tolist()
                b = spec.worldbody.next_body(b)
    if len(jids) < 6:
        return 1.2
    idx = (0, 1, 3, 5) if len(jids) >= 7 else (0, 1, 2, 4)
    z0 = 0.0 if not (jids and np.isfinite(zmin) and abs(zmin) > 0.02) else zmin
    pts = np.vstack([[d.xanchor[jids[idx[0]]][0], d.xanchor[jids[idx[0]]][1], z0],
                     d.xanchor[jids[idx[1]]], d.xanchor[jids[idx[2]]], d.xanchor[jids[idx[3]]]])
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()) + 0.12


def load_robot(name: str, description: str | dict, width: int, height: int, look: dict | None = None,
               cad_tools: dict[str, str] | None = None) -> Robot:
    """`description`: a source string (see load_spec) or dict with `source` and optional `paint`, `base_paint`, `builtin_tool`.
    `look`: Filament lighting/material settings (configs/sim.yaml `render`, with a concrete `env`), or None.
    `cad_tools`: optional mapping {tool_name: "hf:...usda"} of real SimReady CAD grippers."""
    if isinstance(description, dict):
        source = description["source"]
        paint = description.get("paint")
        base_paint = description.get("base_paint")
        has_builtin_tool = bool(description.get("builtin_tool", False))
    else:
        source, paint, base_paint, has_builtin_tool = description, None, None, False
    spec = load_spec(source)
    _add_viewport_scene(spec, width, height)
    approx_reach = _inspect_and_ground_spec(spec)
    cad_geom_names: dict[str, list[str]] = {}
    cad_lengths: dict[str, float] = {}
    if cad_tools and not has_builtin_tool:
        from vdki.sim.grippers import add_cad_grippers_to_spec
        gripper_scale = float(np.clip(approx_reach / 1.15, 0.55, 2.0))
        cad_geom_names, cad_lengths = add_cad_grippers_to_spec(spec, cad_tools, gripper_scale)
    if look:
        _add_filament_look(spec, look)
    model = spec.compile()
    if paint:
        repaint(model, paint)
    data = mujoco.MjData(model)
    mimics = [(int(model.eq_obj1id[e]), int(model.eq_obj2id[e]), *model.eq_data[e, :2].tolist())
              for e in range(model.neq) if model.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT]
    followers = {m[0] for m in mimics}
    joint_ids = [j for j in range(model.njnt)
                 if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and j not in followers]
    if base_paint and joint_ids:
        _paint_base(model, joint_ids, base_paint)
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in joint_ids]
    ranges = np.array([model.jnt_range[j] if model.jnt_limited[j] else (-np.pi, np.pi) for j in joint_ids])
    floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "vdki_floor")
    scene = {floor} | {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in MOUNT_GEOMS}
    proc_tools = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in TOOL_GEOMS}
    cad_geoms = {t: {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, gn) for gn in gns}
                 for t, gns in cad_geom_names.items()}
    cad_bodies = {t: int(model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"vdki_cad_{t}")])
                  for t in cad_geom_names}
    all_tools = proc_tools | {g for gs in cad_geoms.values() for g in gs}
    robot = Robot(name, model, data, joint_ids, names, ranges, floor, list(SEMANTIC_KEYPOINTS),
                  mimics=mimics, scene_geoms=scene, tool_geoms=all_tools, proc_tool_geoms=proc_tools,
                  cad_tool_geoms=cad_geoms, cad_tool_bodies=cad_bodies, cad_tool_lengths=cad_lengths,
                  has_builtin_tool=has_builtin_tool, look=look)
    if look:
        _apply_paint_material(model, np.array([g for g in range(model.ngeom) if g != floor]), look)
    robot.set_joints(np.clip(np.zeros(len(joint_ids)), ranges[:, 0], ranges[:, 1]))
    robot.flange_body, robot.flange_local, robot.flange_axis_local = _find_flange_tip(robot)
    robot.offset_wrist = _is_offset_wrist(robot)
    kp = robot.keypoints_3d()
    robot.reach = float(np.linalg.norm(np.diff(kp, axis=0), axis=1).sum())
    robot.footprint = _base_half_width(robot)
    return robot


def _is_offset_wrist(robot: Robot) -> bool:
    """True for UR / Standard Bots-style 6-axis offset-wrist cobots where J4 (wrist_1) is a pitch joint parallel to J3
    at the far end of the forearm tube, offset from J5 (wrist_2)."""
    if len(robot.joint_ids) != 6:
        return False
    d = robot.data
    j3, j4, j5 = d.xanchor[robot.joint_ids[2]], d.xanchor[robot.joint_ids[3]], d.xanchor[robot.joint_ids[4]]
    ax3, ax4 = d.xaxis[robot.joint_ids[2]], d.xaxis[robot.joint_ids[3]]
    d34, d45, d35 = float(np.linalg.norm(j4 - j3)), float(np.linalg.norm(j5 - j4)), float(np.linalg.norm(j5 - j3))
    return abs(float(np.dot(ax3, ax4))) > 0.9 and d34 > 0.6 * d35 and d45 > 0.03


def _find_flange_tip(robot: Robot) -> tuple[int, np.ndarray, np.ndarray]:
    """Locate the flange face center and outward axis once (in rest pose) in the last arm body's local frame.
    Works across 6-axis and 7-axis URDF/USD robots (including cranked wrists like Franka Panda & KUKA LBR iiwa)."""
    m, d = robot.model, robot.data
    j_wrist = d.xanchor[robot.joint_ids[-2]]
    j_flange = d.xanchor[robot.joint_ids[-1]]
    j_flange_axis = d.xaxis[robot.joint_ids[-1]]
    j_flange_axis = j_flange_axis / max(float(np.linalg.norm(j_flange_axis)), 1e-8)
    last_body = int(m.jnt_bodyid[robot.joint_ids[-1]])

    subtree = {last_body}
    changed = True
    while changed:
        changed = False
        for b in range(m.nbody):
            if m.body_parentid[b] in subtree and b not in subtree:
                subtree.add(b)
                changed = True

    named = []
    for b in subtree:
        bn = (m.body(b).name or "").lower()
        if any(k in bn for k in ("flange", "tool0", "ee_link", "tcp", "hand")):
            named.append((float(np.linalg.norm(d.xpos[b] - j_wrist)), d.xpos[b].copy()))

    if named and max(named, key=lambda x: x[0])[0] > 0.02:
        world_tip = max(named, key=lambda x: x[0])[1]
    else:
        verts = []
        for g in robot.robot_geoms():
            if m.geom_bodyid[g] in subtree and m.geom_group[g] <= 2 and m.geom_dataid[g] >= 0:
                mid = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
                verts.append(v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
        if verts:
            proj = (np.vstack(verts) - j_flange) @ j_flange_axis
            # Pick the flange face side along j_flange_axis (agreeing with j_wrist -> j_flange when aligned)
            hint = float(np.dot(j_flange - j_wrist, j_flange_axis))
            if hint > 0.015:
                world_tip = j_flange + j_flange_axis * max(0.0, float(proj.max()))
            elif hint < -0.015:
                world_tip = j_flange + j_flange_axis * min(0.0, float(proj.min()))
            else:
                world_tip = j_flange + j_flange_axis * float(proj[int(np.argmax(np.abs(proj)))])
        elif np.linalg.norm(j_flange - j_wrist) > 0.02:
            world_tip = j_flange.copy()
        else:
            world_tip = j_flange + j_flange_axis * 0.1

    # Outward axis is the signed last-joint spin axis (exact flange surface normal even on cranked wrists like Panda/iiwa)
    ref_vec = (world_tip - j_flange) if np.linalg.norm(world_tip - j_flange) > 0.01 else (world_tip - j_wrist)
    dot_ax = float(np.dot(ref_vec, j_flange_axis))
    if abs(dot_ax) > 1e-4:
        out_axis = j_flange_axis * (1.0 if dot_ax > 0 else -1.0)
    else:
        out_axis = world_tip - j_wrist
        out_axis = out_axis / max(float(np.linalg.norm(out_axis)), 1e-8)

    r = d.xmat[last_body].reshape(3, 3)
    local_tip = r.T @ (world_tip - d.xpos[last_body])
    local_axis = r.T @ out_axis
    return last_body, local_tip, local_axis


def _base_half_width(robot: Robot) -> float:
    """Largest horizontal extent of the fixed robot base (rest pose), from its mesh vertices."""
    m, d = robot.model, robot.data
    first = m.jnt_bodyid[robot.joint_ids[0]]
    bodies = {0, m.body_parentid[first]}          # the fixed base only, not the turning first link
    ext = 0.05
    for g in robot.robot_geoms():
        if m.geom_bodyid[g] not in bodies or m.geom_group[g] > 2:
            continue
        if m.geom_dataid[g] >= 0 and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            w = v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
            w = w[w[:, 2] < 0.3]                      # only the foot, not the shoulder above it
            if len(w):
                ext = max(ext, float(np.abs(w[:, :2]).max()))
    return ext
