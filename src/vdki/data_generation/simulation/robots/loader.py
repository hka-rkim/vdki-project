"""Build a robot from its description and locate the base, joints and flange."""

import importlib

import mujoco
import numpy as np
from numpy.typing import NDArray

from vdki.data_generation.simulation.config import (
    Lighting,
    RobotDescription,
)
from vdki.dataset.labels import SEMANTIC_KEYPOINTS

from .robot import MAX_VISUAL_GROUP, MOUNT_GEOMS, PARALLEL_THRESHOLD, SEVEN_AXIS, TOOL_GEOMS, Robot
from .scene import _add_filament_look, _add_viewport_scene, _apply_paint_material, _paint_base, _paint_flange

MIN_PAINT_CHROMA = 0.25
GROUND_TOLERANCE_M = 0.02
SIX_AXIS = 6
MIN_WRIST_OFFSET_M = 0.03
AXIS_HINT_M = 0.015
MIN_TIP_DISTANCE_M = 0.01
AXIS_EPSILON = 1e-4
BASE_HEIGHT_LIMIT_M = 0.3

GITHUB = "github:"
HF = "hf:"


def load_spec(description: str) -> mujoco.MjSpec:
    """`description` is either a robot_descriptions module with an MJCF, e.g. "ur5e_mj_description", or
    "github:<owner>/<repo>/<path>[?arg=value&...]" pointing at a xacro/URDF or an MJCF (.xml),
    or "hf:<owner>/<dataset>/<path>" pointing at a SimReady USD asset on Hugging Face."""
    if description.startswith(GITHUB):
        from vdki.data_generation.simulation.robots.urdf import load_github

        return load_github(description.removeprefix(GITHUB))
    if description.startswith(HF):
        from vdki.data_generation.simulation.robots.usd import load_hf

        return load_hf(description.removeprefix(HF))
    desc = importlib.import_module(f"robot_descriptions.{description}")
    return mujoco.MjSpec.from_file(desc.MJCF_PATH)


def repaint(model: mujoco.MjModel, rgb: list[float]) -> None:
    """Give the robot's main paint (the saturated colour covering the most mesh triangles) another colour.
    For descriptions whose visual meshes carry no paint (plain STL with a placeholder URDF colour) or a
    wrong one; the colour comes from the maker's own coloured meshes or product photos (configs/sim.yaml)."""
    area: dict[tuple[float, ...], int] = {}
    for g in range(model.ngeom):
        if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("vdki_"):
            continue
        if model.geom_group[g] > MAX_VISUAL_GROUP or model.geom_dataid[g] < 0 or model.geom_matid[g] >= 0:
            continue
        key = tuple(np.round(model.geom_rgba[g], 3))
        area[key] = area.get(key, 0) + int(model.mesh_facenum[model.geom_dataid[g]])
    if not area:
        return
    # the paint is the most-used saturated colour if it covers a real share of the robot (>= 20% of faces;
    # prevents tiny orange accent rings on dark robots like StandardBots Thor from stealing the repaint);
    # otherwise fall back to the most-used colour overall.
    total_faces = sum(area.values())
    colourful = {
        c: a for c, a in area.items() if max(c[:3]) - min(c[:3]) > MIN_PAINT_CHROMA and a >= 0.20 * total_faces
    }
    main = max(colourful or area, key=(colourful or area).__getitem__)
    for g in range(model.ngeom):
        if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("vdki_"):
            continue
        if model.geom_dataid[g] >= 0 and tuple(np.round(model.geom_rgba[g], 3)) == main:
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
            if m.geom_bodyid[g] not in base_bodies or m.geom_group[g] > MAX_VISUAL_GROUP or m.geom_dataid[g] < 0:
                continue
            if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("vdki_"):
                continue
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[mid] : m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
                w = v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
                zmin = min(zmin, float(w[:, 2].min()))
        if np.isfinite(zmin) and abs(zmin) > GROUND_TOLERANCE_M:
            b = spec.worldbody.first_body()
            while b is not None:
                if not (b.name or "").startswith("vdki_"):
                    pos = np.array(b.pos, dtype=float)
                    pos[2] -= zmin
                    b.pos = pos.tolist()
                b = spec.worldbody.next_body(b)
    if len(jids) < SIX_AXIS:
        return 1.2
    idx = (0, 1, 3, 5) if len(jids) >= SEVEN_AXIS else (0, 1, 2, 4)
    z0 = 0.0 if not (jids and np.isfinite(zmin) and abs(zmin) > GROUND_TOLERANCE_M) else zmin
    pts = np.vstack(
        [
            [d.xanchor[jids[idx[0]]][0], d.xanchor[jids[idx[0]]][1], z0],
            d.xanchor[jids[idx[1]]],
            d.xanchor[jids[idx[2]]],
            d.xanchor[jids[idx[3]]],
        ]
    )
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()) + 0.12


def load_robot(
    name: str,
    description: str | RobotDescription,
    width: int,
    height: int,
    look: Lighting | None = None,
    cad_tools: dict[str, str] | None = None,
) -> Robot:
    """Robot source or description with optional paint, base paint, flange paint and built-in tool.
    `look`: Filament lighting/material settings (configs/sim.yaml `render`, with a concrete `env`), or None.
    `cad_tools`: optional mapping {tool_name: "hf:...usda"} of real SimReady CAD grippers."""
    if isinstance(description, dict):
        source = description["source"]
        paint = description.get("paint")
        base_paint = description.get("base_paint")
        flange_paint = description.get("flange_paint")
        has_builtin_tool = bool(description.get("builtin_tool", False))
    else:
        source, paint, base_paint, flange_paint, has_builtin_tool = description, None, None, None, False
    spec = load_spec(source)
    _add_viewport_scene(spec, width, height)
    approx_reach = _inspect_and_ground_spec(spec)
    cad_geom_names: dict[str, list[str]] = {}
    cad_lengths: dict[str, float] = {}
    if cad_tools and not has_builtin_tool:
        from vdki.data_generation.simulation.robots.grippers import add_cad_grippers_to_spec

        gripper_scale = float(np.clip(approx_reach / 1.15, 0.55, 2.0))
        cad_geom_names, cad_lengths = add_cad_grippers_to_spec(spec, cad_tools, gripper_scale)
    if look:
        _add_filament_look(spec, look)
    model = spec.compile()
    if paint:
        repaint(model, paint)
    data = mujoco.MjData(model)
    mimics = [
        (int(model.eq_obj1id[e]), int(model.eq_obj2id[e]), *model.eq_data[e, :2].tolist())
        for e in range(model.neq)
        if model.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT
    ]
    followers = {m[0] for m in mimics}
    joint_ids = [
        j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and j not in followers
    ]
    if base_paint and joint_ids:
        _paint_base(model, joint_ids, base_paint)
    if flange_paint and joint_ids:
        _paint_flange(model, joint_ids, flange_paint)
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in joint_ids]
    ranges = np.array([model.jnt_range[j] if model.jnt_limited[j] else (-np.pi, np.pi) for j in joint_ids])
    floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "vdki_floor")
    scene = {floor} | {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in MOUNT_GEOMS}
    proc_tools = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in TOOL_GEOMS}
    cad_geoms = {
        t: {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, gn) for gn in gns} for t, gns in cad_geom_names.items()
    }
    cad_bodies = {
        t: int(model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"vdki_cad_{t}")])
        for t in cad_geom_names
    }
    all_tools = proc_tools | {g for gs in cad_geoms.values() for g in gs}
    robot = Robot(
        name,
        model,
        data,
        joint_ids,
        names,
        ranges,
        floor,
        list(SEMANTIC_KEYPOINTS),
        mimics=mimics,
        scene_geoms=scene,
        tool_geoms=all_tools,
        proc_tool_geoms=proc_tools,
        cad_tool_geoms=cad_geoms,
        cad_tool_bodies=cad_bodies,
        cad_tool_lengths=cad_lengths,
        has_builtin_tool=has_builtin_tool,
        look=look,
    )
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
    if len(robot.joint_ids) != SIX_AXIS:
        return False
    d = robot.data
    j3, j4, j5 = d.xanchor[robot.joint_ids[2]], d.xanchor[robot.joint_ids[3]], d.xanchor[robot.joint_ids[4]]
    ax3, ax4 = d.xaxis[robot.joint_ids[2]], d.xaxis[robot.joint_ids[3]]
    d34, d45, d35 = (
        float(np.linalg.norm(j4 - j3)),
        float(np.linalg.norm(j5 - j4)),
        float(np.linalg.norm(j5 - j3)),
    )
    return abs(float(np.dot(ax3, ax4))) > PARALLEL_THRESHOLD and d34 > 0.6 * d35 and d45 > MIN_WRIST_OFFSET_M


def _descendants(m: mujoco.MjModel, last_body: int) -> set[int]:
    subtree = {last_body}
    changed = True
    while changed:
        changed = False
        for b in range(m.nbody):
            if m.body_parentid[b] in subtree and b not in subtree:
                subtree.add(b)
                changed = True

    return subtree


def _flange_vertices(robot: Robot, subtree: set[int]) -> list[NDArray[np.float64]]:
    m, d = robot.model, robot.data
    verts = []
    for g in robot.robot_geoms():
        if m.geom_bodyid[g] in subtree and m.geom_group[g] <= MAX_VISUAL_GROUP and m.geom_dataid[g] >= 0:
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid] : m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            verts.append(v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
    return verts


MIN_FLANGE_DISTANCE_M = 0.02


def _find_flange_tip(robot: Robot) -> tuple[int, NDArray[np.float64], NDArray[np.float64]]:
    """Locate the flange face center and outward axis once (in rest pose) in the last arm body's local frame.
    Works across 6-axis and 7-axis URDF/USD robots (including cranked wrists like Franka Panda & KUKA LBR iiwa)."""
    m, d = robot.model, robot.data
    j_wrist = d.xanchor[robot.joint_ids[-2]]
    j_flange = d.xanchor[robot.joint_ids[-1]]
    j_flange_axis = d.xaxis[robot.joint_ids[-1]]
    j_flange_axis = j_flange_axis / max(float(np.linalg.norm(j_flange_axis)), 1e-8)
    last_body = int(m.jnt_bodyid[robot.joint_ids[-1]])

    subtree = _descendants(m, last_body)
    named = []
    for b in subtree:
        bn = (m.body(b).name or "").lower()
        if any(k in bn for k in ("flange", "tool0", "ee_link", "tcp", "hand")):
            named.append((float(np.linalg.norm(d.xpos[b] - j_wrist)), d.xpos[b].copy()))

    if named and max(named, key=lambda x: x[0])[0] > MIN_FLANGE_DISTANCE_M:
        world_tip = max(named, key=lambda x: x[0])[1]
    else:
        verts = _flange_vertices(robot, subtree)
        if verts:
            proj = (np.vstack(verts) - j_flange) @ j_flange_axis
            # Pick the flange face side along j_flange_axis (agreeing with j_wrist -> j_flange when aligned)
            hint = float(np.dot(j_flange - j_wrist, j_flange_axis))
            if hint > AXIS_HINT_M:
                world_tip = j_flange + j_flange_axis * max(0.0, float(proj.max()))
            elif hint < -AXIS_HINT_M:
                world_tip = j_flange + j_flange_axis * min(0.0, float(proj.min()))
            else:
                world_tip = j_flange + j_flange_axis * float(proj[int(np.argmax(np.abs(proj)))])
        elif np.linalg.norm(j_flange - j_wrist) > MIN_FLANGE_DISTANCE_M:
            world_tip = j_flange.copy()
        else:
            world_tip = j_flange + j_flange_axis * 0.1

    # The signed spin axis is the flange normal even on cranked wrists like Panda/iiwa.
    ref_vec = (
        (world_tip - j_flange) if np.linalg.norm(world_tip - j_flange) > MIN_TIP_DISTANCE_M else (world_tip - j_wrist)
    )
    dot_ax = float(np.dot(ref_vec, j_flange_axis))
    if abs(dot_ax) > AXIS_EPSILON:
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
    bodies = {0, m.body_parentid[first]}  # the fixed base only, not the turning first link
    ext = 0.05
    for g in robot.robot_geoms():
        if m.geom_bodyid[g] not in bodies or m.geom_group[g] > MAX_VISUAL_GROUP:
            continue
        if m.geom_dataid[g] >= 0 and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid] : m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            w = v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
            w = w[w[:, 2] < BASE_HEIGHT_LIMIT_M]  # only the foot, not the shoulder above it
            if len(w):
                ext = max(ext, float(np.abs(w[:, :2]).max()))
    return ext
