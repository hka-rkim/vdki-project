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

import functools
import json
import math
import os
import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import parse_qsl

import mujoco
import numpy as np
import yaml

CACHE_DIR = Path(os.environ.get("VDKI_ROBOT_CACHE", "~/.cache/vdki/robots")).expanduser()

COLLISION_GROUP = 3  # not rendered by default (MuJoCo shows groups 0-2)
VISUAL_GROUP = 1
SKIPPED_TAGS = {"ros2_control", "gazebo", "transmission"}  # ROS runtime config, no geometry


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
    pkgs = {}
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
    others = {}
    for owner in sorted(CACHE_DIR.iterdir()):
        for repo in sorted(owner.iterdir()) if owner.is_dir() else []:
            if repo != repo_root:
                for k, v in find_packages(repo).items():
                    others.setdefault(k, v)
    return {**others, **find_packages(repo_root)}


# --- xacro -------------------------------------------------------------------------------------------------------

class _YamlDict(dict):
    """xacro allows attribute access into loaded YAML (`cfg.kinematics.shoulder`)."""

    def __getattr__(self, key):
        try:
            return _wrap(self[key])
        except KeyError as e:
            raise AttributeError(key) from e

    def __getitem__(self, key):
        return _wrap(dict.__getitem__(self, key))


def _wrap(v):
    return _YamlDict(v) if isinstance(v, dict) and not isinstance(v, _YamlDict) else v


class _YamlLoader(yaml.SafeLoader):
    """xacro's YAML tags for angles (used e.g. in the UR joint limit files)."""


_YamlLoader.add_constructor("!degrees", lambda l, n: math.radians(float(l.construct_scalar(n))))
_YamlLoader.add_constructor("!radians", lambda l, n: float(l.construct_scalar(n)))


class _XacroModule:
    @staticmethod
    def load_yaml(path):
        return _wrap(yaml.load(open(path), Loader=_YamlLoader))


_EVAL_GLOBALS = {"__builtins__": {}, **{k: getattr(math, k) for k in dir(math) if not k.startswith("_")},
                 "radians": math.radians, "degrees": math.degrees, "abs": abs, "min": min, "max": max,
                 "float": float, "int": int, "str": str, "len": len, "bool": bool, "round": round,
                 "True": True, "False": False, "true": True, "false": False, "xacro": _XacroModule,
                 "load_yaml": _XacroModule.load_yaml}


def _is_xacro(tag: str) -> bool:
    return tag.startswith("{") and tag[1:tag.index("}")].rstrip("/#").endswith("xacro")


def _local(tag: str) -> str:
    return tag.split("}", 1)[-1]


def _number(text):
    """xacro treats numeric property/argument text as numbers inside ${...}."""
    if not isinstance(text, str):
        return text
    try:
        return int(text)
    except ValueError:
        try:
            return float(text)
        except ValueError:
            return text


def _truth(value) -> bool:
    if isinstance(value, str):
        v = value.strip().lower()
        if v in ("true", "1"):
            return True
        if v in ("false", "0", ""):
            return False
        raise ValueError(f"not a boolean: {value!r}")
    return bool(value)


class Xacro:
    """Minimal xacro expander, enough for the maker / ROS-Industrial description packages."""

    def __init__(self, packages: dict[str, Path], args: dict[str, str] | None = None):
        self.packages = packages
        self.args = dict(args or {})
        self.macros: dict[str, tuple[list[tuple[str, str | None, bool, bool]], ET.Element]] = {}

    def expand(self, path: Path) -> ET.Element:
        root = ET.parse(path).getroot()
        out = ET.Element(_local(root.tag), {k: v for k, v in root.attrib.items()})
        self.root = {}
        out.extend(self._children(root, self.root, {}))
        return out

    def _dollar(self, text: str, scope: dict) -> str:
        def sub(m):
            inner = re.sub(r"\$\{(.*?)\}", lambda e: _fmt(eval(e.group(1), _EVAL_GLOBALS, scope)), m.group(1))
            cmd, _, arg = inner.strip().partition(" ")
            if cmd == "find":
                return str(self.packages[arg.strip()])
            if cmd == "arg":
                return str(self.args[arg.strip()])
            raise ValueError(f"unsupported substitution $({m.group(1)})")
        return re.sub(r"\$\(((?:[^()$]|\$\{[^}]*\})+)\)", sub, text)

    def _subst(self, text: str, scope: dict):
        text = self._dollar(text, scope)
        full = re.fullmatch(r"\$\{(.*)\}", text.strip(), flags=re.S)
        if full and "${" not in full.group(1):
            return eval(full.group(1), _EVAL_GLOBALS, scope)
        return re.sub(r"\$\{(.*?)\}", lambda m: _fmt(eval(m.group(1), _EVAL_GLOBALS, scope)), text)

    def _str(self, text: str, scope: dict) -> str:
        return _fmt(self._subst(text, scope))

    def _parse_params(self, spec: str) -> list[tuple[str, str | None, bool]]:
        params = []
        for p in spec.split():
            block = p.startswith("*")
            name, sep, default = p.lstrip("*").partition(":=")
            if not sep:
                name, sep, default = name.partition("=")
            inherit = sep and default.startswith("^")  # "^" / "^|default": take the caller's variable of that name
            default = (default.removeprefix("^|") if default != "^" else None) if inherit else (default if sep else None)
            if default is not None and len(default) >= 2 and default[0] == default[-1] and default[0] in "'\"":
                default = default[1:-1]
            params.append((name, default, block, inherit))
        return params

    def _children(self, elem: ET.Element, scope: dict, blocks: dict) -> list[ET.Element]:
        out = []
        for child in elem:
            if not isinstance(child.tag, str):  # comments
                continue
            if not _is_xacro(child.tag):
                if child.tag in SKIPPED_TAGS:
                    continue
                new = ET.Element(child.tag, {k: self._str(v, scope) for k, v in child.attrib.items()})
                new.text = child.text
                new.extend(self._children(child, scope, blocks))
                out.append(new)
                continue
            kind = _local(child.tag)
            if kind == "include":
                inc = ET.parse(self._str(child.get("filename"), scope)).getroot()
                out.extend(self._children(inc, scope, blocks))
            elif kind == "arg":
                self.args.setdefault(child.get("name"), self._dollar(child.get("default", ""), scope))
            elif kind == "property":
                target = {"parent": scope.get("__parent__", scope), "global": self.root}.get(child.get("scope"), scope)
                if child.get("value") is not None:
                    value = _number(self._subst(child.get("value"), scope))
                    target[child.get("name")] = value
                    scope[child.get("name")] = value
                elif child.get("default") is not None:
                    target.setdefault(child.get("name"), _number(self._subst(child.get("default"), scope)))
                else:  # block property
                    blocks[child.get("name")] = child
            elif kind == "macro":
                self.macros[child.get("name")] = (self._parse_params(child.get("params", "")), child)
            elif kind in ("if", "unless"):
                if _truth(self._subst(child.get("value"), scope)) == (kind == "if"):
                    out.extend(self._children(child, scope, blocks))
            elif kind == "insert_block":
                block = blocks[self._str(child.get("name"), scope)]
                # block property: insert its content; block parameter: insert the element itself
                out.extend(self._children(block if _is_xacro(block.tag) else _wrap_elem(block), scope, blocks))
            elif kind == "call" or kind in self.macros:
                name = self._str(child.get("macro"), scope) if kind == "call" else kind
                params, body = self.macros[name]
                local, local_blocks = {**scope, "__parent__": scope}, dict(blocks)
                call_children = [c for c in child if isinstance(c.tag, str)]
                for pname, default, is_block, inherit in params:
                    if is_block:
                        local_blocks[pname] = call_children.pop(0)
                        continue
                    if child.get(pname) is None and inherit and pname in scope:
                        local[pname] = scope[pname]
                        continue
                    raw = child.get(pname, default)
                    if raw is None:
                        raise ValueError(f"macro {name}: missing parameter {pname}")
                    local[pname] = _number(self._subst(raw, scope))
                out.extend(self._children(body, local, local_blocks))
            elif kind in ("element", "attribute"):
                raise ValueError(f"unsupported xacro element <{kind}>")
            else:
                raise ValueError(f"unknown xacro macro or element <{kind}>")
        return out


def _wrap_elem(block: ET.Element) -> ET.Element:
    """A block parameter is a single element; wrap it so _children() yields the element itself."""
    w = ET.Element("wrap")
    w.append(block)
    return w


def _fmt(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    return repr(v) if isinstance(v, float) else str(v)


# --- meshes ------------------------------------------------------------------------------------------------------

def _resolve_mesh(uri: str, packages: dict[str, Path]) -> Path:
    m = re.fullmatch(r"package://([^/]+)/(.+)", uri)
    return packages[m.group(1)] / m.group(2) if m else Path(uri.removeprefix("file://"))


def _material_rgba(mesh) -> tuple[float, ...] | None:
    mat = getattr(mesh.visual, "material", None)
    color = None
    if mat is not None:
        color = getattr(mat, "baseColorFactor", None)
        if color is None:
            color = getattr(mat, "diffuse", None)
    elif getattr(mesh.visual, "kind", None) in ("face", "vertex"):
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
        scene = trimesh.load(path, force="scene")
        unit = collada.Collada(str(path), ignore=[collada.common.DaeError]).assetInfo.unitmeter or 1.0
        groups: dict = {}
        for node in scene.graph.nodes_geometry:
            transform, geom_name = scene.graph[node]
            mesh = scene.geometry[geom_name].copy()
            if not hasattr(mesh, "faces") or len(mesh.faces) == 0 or len(mesh.vertices) < 4:
                continue  # MuJoCo needs at least 4 vertices per mesh
            mesh.apply_transform(transform)
            groups.setdefault(_material_rgba(mesh), []).append(mesh)
        parts = []
        for k, (rgba, meshes) in enumerate(groups.items()):
            merged = trimesh.util.concatenate(meshes)
            merged.apply_scale(unit)  # trimesh ignores the COLLADA <unit>
            out = path.with_name(f"{path.name}.{k}.obj")
            merged.export(out, include_color=False, include_texture=False)
            parts.append({"file": out.name, "rgba": rgba})
        index.write_text(json.dumps(parts))
    return tuple((path.with_name(p["file"]), tuple(p["rgba"]) if p["rgba"] else None)
                 for p in json.loads(index.read_text()))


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

def _floats(s: str | None, default) -> list[float]:
    return [float(x) for x in s.split()] if s else list(default)


def _rpy_quat(rpy) -> np.ndarray:
    r, p, y = rpy
    q = np.zeros(4)
    mujoco.mju_euler2Quat(q, np.array([r, p, y]), "XYZ")  # URDF: fixed-axis roll, pitch, yaw
    return q


def _origin(elem: ET.Element | None):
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
            return materials[mat.get("name")]
    return [0.7, 0.7, 0.7, 1]


def spec_from_urdf(urdf: ET.Element, packages: dict[str, Path]) -> mujoco.MjSpec:
    spec = mujoco.MjSpec()
    spec.modelname = urdf.get("name", "robot")
    spec.compiler.degree = False  # URDF angles are radians
    spec.compiler.inertiafromgeom = mujoco.mjtInertiaFromGeom.mjINERTIAFROMGEOM_FALSE
    links = {l.get("name"): l for l in urdf.findall("link")}
    joints = urdf.findall("joint")
    # named materials may be defined at the top level or inline in the first visual that uses them
    materials = {m.get("name"): _floats(m.find("color").get("rgba"), (0.7, 0.7, 0.7, 1))
                 for m in urdf.iter("material") if m.get("name") and m.find("color") is not None}
    children = {}
    for j in joints:
        children.setdefault(j.find("parent").get("link"), []).append(j)
    child_links = {j.find("child").get("link") for j in joints}
    roots = [n for n in links if n not in child_links]
    meshes: dict[Path, str] = {}

    def parts_of(mesh_el):
        return _mesh_parts(_resolve_mesh(mesh_el.get("filename"), packages))

    def add_geoms(body, link):
        collision_extents = [_extent(tuple(p for p, _ in parts_of(m))) * max(_floats(m.get("scale"), (1,)))
                             for m in link.findall("collision/geometry/mesh")]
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
                scale = tuple(scale)
                pos, quat = _origin(el)
                for k, (path, part_rgba) in enumerate(parts):
                    key = (path, scale)
                    if key not in meshes:
                        meshes[key] = f"m{len(meshes)}"
                        # shell inertia: thin decal-like parts have no volume (inertia is irrelevant here anyway)
                        spec.add_mesh(name=meshes[key], file=str(path), scale=list(scale),
                                      inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
                    g = body.add_geom(name=f"{link.get('name')}_{kind}{i}_{k}", type=mujoco.mjtGeom.mjGEOM_MESH,
                                      meshname=meshes[key], pos=pos, quat=quat)
                    if kind == "visual":
                        rgba = list(part_rgba) if part_rgba else _rgba(el, materials)
                        g.group, g.contype, g.conaffinity, g.rgba = VISUAL_GROUP, 0, 0, rgba
                    else:
                        g.group, g.rgba = COLLISION_GROUP, [1, 0, 0, 0.3]

    def add_link(parent_body, link_name, joint):
        if joint is None and link_name == "world":  # URDF convention for the fixed frame = MuJoCo's world body
            body = parent_body
            add_geoms(body, links[link_name])
            for j in children.get(link_name, []):
                add_link(body, j.find("child").get("link"), j)
            return
        pos, quat = _origin(joint)
        body = parent_body.add_body(name=link_name, pos=pos, quat=quat)
        body.mass, body.inertia, body.explicitinertial = 1.0, [1e-2, 1e-2, 1e-2], True
        if joint is not None and joint.get("type") in ("revolute", "continuous", "prismatic"):
            jtype = mujoco.mjtJoint.mjJNT_SLIDE if joint.get("type") == "prismatic" else mujoco.mjtJoint.mjJNT_HINGE
            axis = _floats(joint.find("axis").get("xyz") if joint.find("axis") is not None else None, (1, 0, 0))
            mj = body.add_joint(name=joint.get("name"), type=jtype, axis=axis)
            limit = joint.find("limit")
            if joint.get("type") != "continuous" and limit is not None and limit.get("lower") is not None:
                mj.range = [float(limit.get("lower")), float(limit.get("upper"))]
                mj.limited = mujoco.mjtLimited.mjLIMITED_TRUE
        add_geoms(body, links[link_name])
        for j in children.get(link_name, []):
            add_link(body, j.find("child").get("link"), j)

    for root in roots:
        add_link(spec.worldbody, root, None)
    # Mimic joints (hydraulic cylinders, parallel linkages) follow another joint: q = offset + multiplier * q_master.
    # Stored as MuJoCo joint equalities; Robot.set_joints applies them kinematically.
    for j in joints:
        mimic = j.find("mimic")
        if mimic is not None:
            spec.add_equality(type=mujoco.mjtEq.mjEQ_JOINT, name1=j.get("name"), name2=mimic.get("joint"),
                              objtype=mujoco.mjtObj.mjOBJ_JOINT,
                              data=[float(mimic.get("offset", 0)), float(mimic.get("multiplier", 1)), 0, 0, 0,
                                    0, 0, 0, 0, 0, 0, 0])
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
    urdf = (Xacro(packages, dict(parse_qsl(query))).expand(path) if path.suffix == ".xacro"
            else ET.parse(path).getroot())
    return spec_from_urdf(urdf, packages)
