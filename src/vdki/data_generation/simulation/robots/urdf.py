"""Load robots from maker / ROS-Industrial repositories (xacro/URDF) into a MuJoCo MjSpec.

Robot makers publish their arms as ROS description packages (xacro macros, meshes referenced as
package://<pkg>/...). This module
  * clones the GitHub repos on demand into a cache directory (CACHE_DIR/<owner>/<repo>),
  * expands the xacro subset these packages use (include, property, arg, macro with default and block
    parameters, insert_block, call, if/unless, ${...} with xacro.load_yaml); ROS-only blocks such as
    <ros2_control>, <gazebo> and <transmission> are skipped,
  * builds the kinematic tree directly as an MjSpec: visual meshes are rendered (group 1, no contacts),
    collision meshes only collide (group 3, hidden by the renderer).
MuJoCo cannot read COLLADA (.dae), so those visual meshes are converted to .obj once with trimesh.
Some packages mix units (inch COLLADA, a visual STL in cm); visual meshes are rescaled to their collision mesh.

A robot source is "github:<owner>/<repo>/<path to .urdf.xacro or .urdf>[?arg=value&...]", e.g.
"github:FANUC-CORPORATION/fanuc_description/fanuc_m20_description/robot/m20_12_23d.urdf.xacro" or
"github:UniversalRobots/Universal_Robots_ROS2_Description/urdf/ur.urdf.xacro?ur_type=ur10e&name=ur".
"""

from __future__ import annotations

import functools
import json
import os
import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import parse_qsl

import mujoco
import numpy as np
from numpy.typing import NDArray

from .xacro import Xacro

if TYPE_CHECKING:
    import trimesh


MIN_MESH_VERTICES = 4

CACHE_DIR = Path(os.environ.get("VDKI_ROBOT_CACHE", "~/.cache/vdki/robots")).expanduser()

COLLISION_GROUP = 3  # not rendered by default (MuJoCo shows groups 0-2)
VISUAL_GROUP = 1


# --- repos & packages -------------------------------------------------------------------------------------------


def ensure_repo(owner: str, repo: str) -> Path:
    path = CACHE_DIR / owner / repo
    if not path.exists():
        url = f"https://github.com/{owner}/{repo}.git"
        print(f"cloning {url} -> {path}", flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", "--depth", "1", url, str(path)], check=True)
    return path


@functools.cache
def find_packages(root: Path) -> dict[str, Path]:
    """ROS package name -> directory, for every package.xml below root."""
    pkgs: dict[str, Path] = {}
    for xml in sorted(root.rglob("package.xml")):
        try:
            name = ET.parse(xml).getroot().findtext("name")
        except ET.ParseError:
            continue
        if name:
            pkgs.setdefault(name.strip(), xml.parent)
    return pkgs


def packages_for(repo_root: Path) -> dict[str, Path]:
    """Packages of all cached repos (descriptions may use another repo's packages); the robot's own repo wins
    on name clashes (e.g. kuka_resources exists in two KUKA repos)."""
    others: dict[str, Path] = {}
    for owner in sorted(CACHE_DIR.iterdir()):
        for repo in sorted(owner.iterdir()) if owner.is_dir() else []:
            if repo != repo_root:
                for k, v in find_packages(repo).items():
                    others.setdefault(k, v)
    return {**others, **find_packages(repo_root)}


# --- meshes ------------------------------------------------------------------------------------------------------


def _resolve_mesh(uri: str, packages: dict[str, Path]) -> Path:
    m = re.fullmatch(r"package://([^/]+)/(.+)", uri)
    return packages[m.group(1)] / m.group(2) if m else Path(uri.removeprefix("file://"))


def _material_rgba(mesh: trimesh.Trimesh) -> tuple[float, ...] | None:
    import trimesh

    mat = getattr(mesh.visual, "material", None)
    color = None
    if mat is not None:
        color = getattr(mat, "baseColorFactor", None)
        if color is None:
            color = getattr(mat, "diffuse", None)
    elif isinstance(mesh.visual, trimesh.visual.ColorVisuals) and mesh.visual.kind in ("face", "vertex"):
        color = mesh.visual.face_colors.mean(axis=0)
    if color is None:
        return None
    c = np.asarray(color, dtype=float)
    c = c / 255.0 if c.max() > 1.0 else c
    return tuple(np.round(np.append(c[:3], 1.0), 3).tolist())


@functools.cache
def _mesh_parts(path: Path) -> tuple[tuple[Path, tuple[float, ...] | None], ...]:
    """MuJoCo-readable mesh files for one URDF mesh, with their colour (None = use the URDF material).
    COLLADA files are split by material into .obj parts (MuJoCo has one colour per geom, the .dae files
    carry the real paint: UR's blue joint caps, black cable covers, ...). The split is cached next to the .dae."""
    if path.suffix.lower() != ".dae":
        return ((path, None),)
    index = path.with_name(path.name + ".parts.json")
    if not index.exists():
        import collada
        import trimesh

        scene = trimesh.load_scene(path)
        unit = collada.Collada(str(path), ignore=[collada.common.DaeError]).assetInfo.unitmeter or 1.0
        groups: dict[tuple[float, ...] | None, list[trimesh.Trimesh]] = {}
        for node in scene.graph.nodes_geometry:
            transform, geom_name = scene.graph[node]
            mesh = scene.geometry[geom_name].copy()
            if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0 or len(mesh.vertices) < MIN_MESH_VERTICES:
                continue  # MuJoCo needs at least 4 vertices per mesh
            mesh.apply_transform(transform)
            groups.setdefault(_material_rgba(mesh), []).append(mesh)
        parts = []
        for k, (rgba, meshes) in enumerate(groups.items()):
            merged = trimesh.util.concatenate(meshes)
            if not isinstance(merged, trimesh.Trimesh):
                raise ValueError(f"{path}: invalid triangle mesh")
            merged.apply_scale(unit)  # trimesh ignores the COLLADA <unit>
            out = path.with_name(f"{path.name}.{k}.obj")
            merged.export(out, include_color=False, include_texture=False)
            parts.append({"file": out.name, "rgba": rgba})
        index.write_text(json.dumps(parts))
    return tuple(
        (path.with_name(p["file"]), tuple(p["rgba"]) if p["rgba"] else None) for p in json.loads(index.read_text())
    )


@functools.cache
def _extent(paths: tuple[Path, ...]) -> float:
    """Largest bounding-box side over mesh files (in file units)."""
    import trimesh

    bounds = np.array([trimesh.load(p, force="mesh").bounds for p in paths])
    return float((bounds[:, 1].max(0) - bounds[:, 0].min(0)).max())


# Unit mix-ups seen in the ROS-Industrial meshes: mm/cm/m and inch
_UNIT_FACTORS = np.array([1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0, 0.0254, 1 / 0.0254])


def _unit_fix(visual_extent: float, collision_extent: float) -> float:
    """Scale factor for a visual mesh whose size is off from its link's collision mesh by a unit factor
    (e.g. a visual STL in cm); 1.0 if they roughly agree."""
    ratio = collision_extent / visual_extent
    err = np.abs(np.log(_UNIT_FACTORS / ratio))
    best = int(np.argmin(err))
    return float(_UNIT_FACTORS[best]) if err[best] < np.log(1.25) else 1.0


# --- URDF -> MjSpec -------------------------------------------------------------------------------------------------


def _floats(s: str | None, default: tuple[float, ...]) -> list[float]:
    return [float(x) for x in s.split()] if s else list(default)


def _rpy_quat(rpy: list[float]) -> NDArray[np.float64]:
    r, p, y = rpy
    q = np.zeros(4)
    mujoco.mju_euler2Quat(q, np.array([r, p, y]), "XYZ")  # URDF: fixed-axis roll, pitch, yaw
    return q


def _origin(elem: ET.Element | None) -> tuple[list[float], NDArray[np.float64]]:
    o = elem.find("origin") if elem is not None else None
    xyz = _floats(o.get("xyz") if o is not None else None, (0, 0, 0))
    rpy = _floats(o.get("rpy") if o is not None else None, (0, 0, 0))
    return xyz, _rpy_quat(rpy)


def _rgba(visual: ET.Element, materials: dict[str, list[float]]) -> list[float]:
    mat = visual.find("material")
    if mat is not None:
        color = mat.find("color")
        if color is not None:
            return _floats(color.get("rgba"), (0.7, 0.7, 0.7, 1))
        if mat.get("name") in materials:
            return materials[mat.attrib["name"]]
    return [0.7, 0.7, 0.7, 1]


def _joint_link(joint: ET.Element, kind: str) -> str:
    element = joint.find(kind)
    if element is None:
        raise ValueError(f"Missing {kind} link in joint {joint.get('name')}")
    return element.attrib["link"]


def _add_geoms(
    body: mujoco.MjsBody,
    link: ET.Element,
    spec: mujoco.MjSpec,
    packages: dict[str, Path],
    materials: dict[str, list[float]],
    meshes: dict[tuple[Path, tuple[float, ...]], str],
) -> None:
    def parts_of(mesh_el: ET.Element) -> tuple[tuple[Path, tuple[float, ...] | None], ...]:
        return _mesh_parts(_resolve_mesh(mesh_el.attrib["filename"], packages))

    collision_extents = [
        _extent(tuple(p for p, _ in parts_of(m))) * max(_floats(m.get("scale"), (1,)))
        for m in link.findall("collision/geometry/mesh")
    ]
    for kind in ("visual", "collision"):
        for i, el in enumerate(link.findall(kind)):
            mesh = el.find("geometry/mesh")
            if mesh is None:  # boxes/cylinders/spheres are not used by these packages
                continue
            parts = parts_of(mesh)
            scale = _floats(mesh.get("scale"), (1, 1, 1))
            if kind == "visual" and len(collision_extents) == 1 and len(link.findall("visual")) == 1:
                fix = _unit_fix(_extent(tuple(p for p, _ in parts)) * max(scale), collision_extents[0])
                scale = [x * fix for x in scale]

            pos, quat = _origin(el)
            for k, (path, part_rgba) in enumerate(parts):
                key = (path, tuple(scale))
                if key not in meshes:
                    meshes[key] = f"m{len(meshes)}"
                    # shell inertia: thin decal-like parts have no volume (inertia is irrelevant here anyway)
                    spec.add_mesh(
                        name=meshes[key],
                        file=str(path),
                        scale=list(scale),
                        inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL,
                    )
                g = body.add_geom(
                    name=f"{link.get('name')}_{kind}{i}_{k}",
                    type=mujoco.mjtGeom.mjGEOM_MESH,
                    meshname=meshes[key],
                    pos=pos,
                    quat=quat,
                )
                if kind == "visual":
                    rgba = list(part_rgba) if part_rgba else _rgba(el, materials)
                    g.group, g.contype, g.conaffinity, g.rgba = VISUAL_GROUP, 0, 0, rgba
                else:
                    g.group, g.rgba = COLLISION_GROUP, [1, 0, 0, 0.3]


def spec_from_urdf(urdf: ET.Element, packages: dict[str, Path]) -> mujoco.MjSpec:
    spec = mujoco.MjSpec()
    spec.modelname = urdf.get("name", "robot")
    spec.compiler.degree = False  # URDF angles are radians
    spec.compiler.inertiafromgeom = mujoco.mjtInertiaFromGeom.mjINERTIAFROMGEOM_FALSE
    links = {link.attrib["name"]: link for link in urdf.findall("link")}
    joints = urdf.findall("joint")
    # named materials may be defined at the top level or inline in the first visual that uses them
    materials = {
        m.attrib["name"]: _floats(color.get("rgba"), (0.7, 0.7, 0.7, 1))
        for m in urdf.iter("material")
        if m.get("name") and (color := m.find("color")) is not None
    }
    children: dict[str, list[ET.Element]] = {}
    for j in joints:
        children.setdefault(_joint_link(j, "parent"), []).append(j)
    child_links = {_joint_link(j, "child") for j in joints}
    roots = [n for n in links if n not in child_links]
    meshes: dict[tuple[Path, tuple[float, ...]], str] = {}

    def add_link(parent_body: mujoco.MjsBody, link_name: str, joint: ET.Element | None) -> None:
        if joint is None and link_name == "world":  # URDF convention for the fixed frame = MuJoCo's world body
            body = parent_body
            _add_geoms(body, links[link_name], spec, packages, materials, meshes)
            for j in children.get(link_name, []):
                add_link(body, _joint_link(j, "child"), j)
            return
        pos, quat = _origin(joint)
        body = parent_body.add_body(name=link_name, pos=pos, quat=quat)
        body.mass, body.inertia, body.explicitinertial = 1.0, [1e-2, 1e-2, 1e-2], True
        if joint is not None and joint.get("type") in ("revolute", "continuous", "prismatic"):
            jtype = mujoco.mjtJoint.mjJNT_SLIDE if joint.get("type") == "prismatic" else mujoco.mjtJoint.mjJNT_HINGE
            axis = _floats(
                axis_element.get("xyz") if (axis_element := joint.find("axis")) is not None else None, (1, 0, 0)
            )
            mj = body.add_joint(name=joint.get("name"), type=jtype, axis=axis)
            limit = joint.find("limit")
            if joint.get("type") != "continuous" and limit is not None and limit.get("lower") is not None:
                mj.range = [float(limit.attrib["lower"]), float(limit.attrib["upper"])]
                mj.limited = mujoco.mjtLimited.mjLIMITED_TRUE
        _add_geoms(body, links[link_name], spec, packages, materials, meshes)
        for j in children.get(link_name, []):
            add_link(body, _joint_link(j, "child"), j)

    for root in roots:
        add_link(spec.worldbody, root, None)
    # Mimic joints (hydraulic cylinders, parallel linkages) follow another joint: q = offset + multiplier * q_master.
    # Stored as MuJoCo joint equalities; Robot.set_joints applies them kinematically.
    for j in joints:
        mimic = j.find("mimic")
        if mimic is not None:
            spec.add_equality(
                type=mujoco.mjtEq.mjEQ_JOINT,
                name1=j.get("name"),
                name2=mimic.get("joint"),
                objtype=mujoco.mjtObj.mjOBJ_JOINT,
                data=[
                    float(mimic.get("offset", 0)),
                    float(mimic.get("multiplier", 1)),
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                ],
            )
    return spec


def load_github(source: str) -> mujoco.MjSpec:
    """source = "<owner>/<repo>/<path>[?arg=value&...]" (see module docstring); the repo is cloned if missing."""
    path_part, _, query = source.partition("?")
    owner, repo, rel = path_part.split("/", 2)
    root = ensure_repo(owner, repo)
    packages = packages_for(root)
    path = root / rel
    if path.suffix == ".xml":  # MJCF, e.g. from mujoco_menagerie
        return mujoco.MjSpec.from_file(str(path))
    urdf = Xacro(packages, dict(parse_qsl(query))).expand(path) if path.suffix == ".xacro" else ET.parse(path).getroot()
    return spec_from_urdf(urdf, packages)
