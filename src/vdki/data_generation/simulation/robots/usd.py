"""Load robots from OpenUSD (SimReady / Isaac Sim assets on Hugging Face) into a MuJoCo MjSpec.

Robot makers and NVIDIA publish robots as SimReady USD packages, e.g. datasets nvidia/isaacsim-assets,
Comau/S18-17 or standardbots/simready-thor (listed in NVIDIA's SimReady Central). This module
  * downloads one asset folder of such a dataset into CACHE_DIR/hf/<owner>/<dataset>/,
  * reads rigid bodies (UsdPhysics.RigidBodyAPI) and revolute/prismatic/fixed joints in their authored rest pose,
  * turns render meshes into visual geoms grouped by body and colour (group 1, no contacts) and collision
    meshes (UsdPhysics.CollisionAPI or purpose "guide") into collision geoms (group 3).
A robot source is "hf:<owner>/<dataset>/<path to the root .usd/.usda>", e.g.
"hf:nvidia/isaacsim-assets/fanuc_m900ib700/m900ib700.usda".
"""

from __future__ import annotations

import json
import math
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import mujoco
import numpy as np
from numpy.typing import NDArray

from .urdf import CACHE_DIR, COLLISION_GROUP, MIN_MESH_VERTICES, VISUAL_GROUP

if TYPE_CHECKING:
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

RGB_CHANNELS = 3

DOWNLOAD_ATTEMPTS = 3
HF = "https://huggingface.co"
SKIP_PARTS = (".thumbs/", "previous_evidence", "/preview/")  # not needed to load the robot


# --- download -----------------------------------------------------------------------------------------------------


def ensure_hf_asset(owner: str, dataset: str, rel: str) -> Path:
    """Download the top-level folder of `rel` from the dataset (once) and return the local path of `rel`."""
    root = CACHE_DIR / "hf" / owner / dataset
    folder = rel.split("/", 1)[0]
    done = root / folder / ".vdki_complete"
    if not done.exists():
        api = f"{HF}/api/datasets/{owner}/{dataset}/tree/main/{urllib.parse.quote(folder)}?recursive=true"
        files = [f["path"] for f in json.load(urllib.request.urlopen(api)) if f["type"] == "file"]
        print(f"downloading {owner}/{dataset}/{folder} ({len(files)} files) -> {root}", flush=True)
        for f in files:
            if any(s in f for s in SKIP_PARTS):
                continue
            out = root / f
            if not out.exists():
                out.parent.mkdir(parents=True, exist_ok=True)
                url = f"{HF}/datasets/{owner}/{dataset}/resolve/main/{urllib.parse.quote(f)}"
                for attempt in range(DOWNLOAD_ATTEMPTS):
                    try:
                        with urllib.request.urlopen(url, timeout=30) as r:
                            tmp = out.with_suffix(out.suffix + ".part")
                            tmp.write_bytes(r.read())
                            tmp.replace(out)
                        break
                    except Exception:
                        if attempt == DOWNLOAD_ATTEMPTS - 1:
                            raise
        done.write_text("")
    return root / rel


# --- colours ------------------------------------------------------------------------------------------------------

_COLOUR_INPUTS = ("diffuseColor", "diffuse_color_constant", "base_color_factor", "base_color")


def _material_rgb(material: UsdShade.Material) -> tuple[float, float, float] | None:
    """Base colour of a UsdShade material: UsdPreviewSurface first, then OmniPBR / glTF PBR inputs;
    follows connections to material interface inputs and averages UsdUVTexture images."""
    from pxr import Usd, UsdShade

    shaders = [
        UsdShade.Shader(p)
        for p in Usd.PrimRange(material.GetPrim(), Usd.TraverseInstanceProxies())
        if p.IsA(UsdShade.Shader)
    ]
    shaders.sort(key=lambda s: s.GetIdAttr().Get() != "UsdPreviewSurface")
    for name in _COLOUR_INPUTS:
        for shader in shaders:
            inp = shader.GetInput(name)
            if not inp:
                continue
            for attr in inp.GetValueProducingAttributes():
                value = attr.Get()
                if value is not None and not isinstance(value, str) and len(value) >= RGB_CHANNELS:
                    return float(value[0]), float(value[1]), float(value[2])
                producer = UsdShade.Shader(attr.GetPrim())
                if producer and producer.GetIdAttr().Get() == "UsdUVTexture":
                    rgb = _texture_mean(producer)
                    if rgb:
                        return rgb
    return None


def _texture_mean(texture_shader: UsdShade.Shader) -> tuple[float, float, float] | None:
    from PIL import Image

    asset = texture_shader.GetInput("file").Get() if texture_shader.GetInput("file") else None
    path = asset.resolvedPath if asset is not None else ""
    if not path or not Path(path).exists():
        return None
    img = np.asarray(Image.open(path).convert("RGB").resize((64, 64)), dtype=float) / 255.0
    return tuple(img.reshape(-1, 3).mean(0).tolist())


# --- geometry helpers -----------------------------------------------------------------------------------------------


def _matrix(gf_matrix: Gf.Matrix4d) -> NDArray[np.float64]:
    """Gf.Matrix4d (row-vector convention) -> MIN_MESH_VERTICESx4 column-vector matrix."""
    return np.array(gf_matrix, dtype=float).T


def _rigid(m: NDArray[np.float64]) -> NDArray[np.float64]:
    """Drop scale/shear: orthonormalise the rotation part (keeps translation)."""
    u, _, vt = np.linalg.svd(m[:3, :3])
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1
        r = u @ vt
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = r, m[:3, 3]
    return out


def _quat_wxyz(r: NDArray[np.float64]) -> NDArray[np.float64]:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(r).reshape(-1))
    return q


def _gf_quat_to_mat(q: Gf.Quatf) -> NDArray[np.float64]:
    w, (x, y, z) = q.GetReal(), q.GetImaginary()
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.array([w, x, y, z], dtype=float))
    return m.reshape(3, 3)


def _triangles(mesh: UsdGeom.Mesh, face_ids: list[int] | None = None) -> NDArray[np.int64]:
    """Fan-triangulate (selected) faces of a UsdGeom.Mesh -> (n, 3) vertex indices."""
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get() or [], dtype=int)
    idx = np.asarray(mesh.GetFaceVertexIndicesAttr().Get() or [], dtype=int)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    faces = range(len(counts)) if face_ids is None else face_ids
    tris = []
    for f in faces:
        s, c = starts[f], counts[f]
        for k in range(1, c - 1):
            tris.append((idx[s], idx[s + k], idx[s + k + 1]))
    return np.asarray(tris, dtype=int).reshape(-1, 3)


# --- USD -> MjSpec ----------------------------------------------------------------------------------------------------


type Frames = dict[Sdf.Path, NDArray[np.float64]]
type Joint = tuple[Sdf.Path, Usd.Prim]
type MeshGroups = dict[
    tuple[Sdf.Path, str, tuple[float, ...] | None], list[tuple[NDArray[np.float64], NDArray[np.int64]]]
]


def material_parts(mesh: UsdGeom.Mesh, prim: Usd.Prim) -> list[tuple[Usd.Prim, list[int] | None]]:
    """Partition a mesh by material, including faces outside authored subsets."""
    from pxr import UsdGeom

    used: set[int] = set()
    parts: list[tuple[Usd.Prim, list[int] | None]] = []
    for subset in UsdGeom.Subset.GetAllGeomSubsets(mesh):
        ids = list(subset.GetIndicesAttr().Get() or [])
        used.update(ids)
        if ids:
            parts.append((subset.GetPrim(), ids))
    remaining = [i for i in range(len(mesh.GetFaceVertexCountsAttr().Get())) if i not in used] if used else None
    if remaining is None or remaining:
        parts.append((prim, remaining))
    return parts


def _collect_meshes(
    prims: list[Usd.Prim], body_frame: Frames, world: Callable[[Usd.Prim], NDArray[np.float64]]
) -> MeshGroups:
    from pxr import UsdGeom, UsdPhysics, UsdShade

    def owner(prim: Usd.Prim) -> Sdf.Path | None:
        p = prim
        while p and p.GetPath() not in body_frame:
            p = p.GetParent()
        return p.GetPath() if p else None

    soups: MeshGroups = {}
    for p in prims:
        if not p.IsA(UsdGeom.Mesh):
            continue
        b = owner(p)
        if b is None:
            continue
        img = UsdGeom.Imageable(p)
        purpose = img.ComputePurpose()
        collision = p.HasAPI(UsdPhysics.CollisionAPI) or purpose == UsdGeom.Tokens.guide
        visible = (
            purpose in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render)
            and img.ComputeVisibility() != UsdGeom.Tokens.invisible
        )
        if not (collision or visible):
            continue
        mesh = UsdGeom.Mesh(p)
        pts = np.asarray(mesh.GetPointsAttr().Get() or [], dtype=float)
        if len(pts) < MIN_MESH_VERTICES:
            continue
        local = np.linalg.inv(body_frame[b]) @ world(p)
        pts = pts @ local[:3, :3].T * 1.0 + local[:3, 3]
        if visible:
            for prim, ids in material_parts(mesh, p):
                mat = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
                rgb = (_material_rgb(mat) if mat else None) or (0.7, 0.7, 0.7)
                key = (b, "visual", tuple(np.round(rgb, 3)))
                soups.setdefault(key, []).append((pts, _triangles(mesh, ids)))
        if collision:
            soups.setdefault((b, "collision", None), []).append((pts, _triangles(mesh)))
    if not any(k[1] == "collision" for k in soups):  # no collision shapes authored: collide with the visuals
        for (b, _kind, _), items in list(soups.items()):
            soups.setdefault((b, "collision", None), []).extend(items)

    return soups


def _add_geoms(
    spec: mujoco.MjSpec, mj_body: mujoco.MjsBody, b: Sdf.Path, soups: MeshGroups, mesh_count: list[int]
) -> None:
    for (ob, kind, rgb), items in soups.items():
        if ob != b:
            continue
        points, indices, off = [], [], 0
        for pts, tris in items:
            points.append(pts)
            indices.append(tris + off)
            off += len(pts)
        verts, faces = np.concatenate(points), np.concatenate(indices)
        if len(faces) == 0:
            continue
        used = np.unique(faces)  # drop unreferenced points
        remap = np.full(len(verts), -1)
        remap[used] = np.arange(len(used))
        verts, faces = verts[used], remap[faces]
        name = f"usd{mesh_count[0]}"
        mesh_count[0] += 1
        spec.add_mesh(
            name=name,
            uservert=verts.reshape(-1).tolist(),
            userface=faces.reshape(-1).tolist(),
            inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL,
        )
        g = mj_body.add_geom(name=f"{name}_{kind}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name)
        if rgb is not None:
            g.group, g.contype, g.conaffinity, g.rgba = VISUAL_GROUP, 0, 0, [*rgb, 1.0]
        else:
            g.group, g.rgba = COLLISION_GROUP, [1, 0, 0, 0.3]


def _add_joint(mj_body: mujoco.MjsBody, joint: Joint, child: Sdf.Path, body_frame: Frames, mpu: float) -> None:
    from pxr import UsdPhysics

    parent, prim = joint
    if prim.IsA(UsdPhysics.FixedJoint) or not (
        prim.IsA(UsdPhysics.RevoluteJoint) or prim.IsA(UsdPhysics.PrismaticJoint)
    ):
        return
    typed = UsdPhysics.RevoluteJoint(prim) if prim.IsA(UsdPhysics.RevoluteJoint) else UsdPhysics.PrismaticJoint(prim)
    j = UsdPhysics.Joint(prim)
    axis_name = typed.GetAxisAttr().Get() or "X"
    axis = {"X": np.array([1.0, 0, 0]), "Y": np.array([0, 1.0, 0]), "Z": np.array([0, 0, 1.0])}[axis_name]
    r1 = _gf_quat_to_mat(j.GetLocalRot1Attr().Get())
    r0 = _gf_quat_to_mat(j.GetLocalRot0Attr().Get())
    child_frame = body_frame[child]
    # joint anchor in the child body frame (local positions are in the body's unit space)
    anchor = np.array(j.GetLocalPos1Attr().Get(), dtype=float) * mpu
    axis_child = r1 @ axis
    revolute = prim.IsA(UsdPhysics.RevoluteJoint)
    mj = mj_body.add_joint(
        name=prim.GetName(),
        type=mujoco.mjtJoint.mjJNT_HINGE if revolute else mujoco.mjtJoint.mjJNT_SLIDE,
        pos=anchor,
        axis=axis_child,
    )
    lo, hi = typed.GetLowerLimitAttr().Get(), typed.GetUpperLimitAttr().Get()
    if lo is None or hi is None or not (math.isfinite(lo) and math.isfinite(hi)):
        return
    if revolute:
        lo, hi = math.radians(lo), math.radians(hi)
        # angle of the authored rest pose: rotation between the two joint frames about the axis
        f0 = body_frame[parent][:3, :3] @ r0
        f1 = child_frame[:3, :3] @ r1
        rel = f0.T @ f1
        q = _quat_wxyz(rel)
        rest = 2 * math.atan2(float(np.dot(q[1:], axis)), q[0])
        rest = (rest + math.pi) % (2 * math.pi) - math.pi
        lo, hi = lo - rest, hi - rest
    else:
        lo, hi = lo * mpu, hi * mpu
    mj.range = [lo, hi]
    mj.limited = mujoco.mjtLimited.mjLIMITED_TRUE


def spec_from_usd(path: Path) -> mujoco.MjSpec:
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(str(path))
    mpu = UsdGeom.GetStageMetersPerUnit(stage) or 1.0
    up = np.eye(4)
    if UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.y:  # MuJoCo is z-up
        up[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
    t0 = Usd.TimeCode.Default()
    xf_cache = UsdGeom.XformCache(t0)

    def world(prim: Usd.Prim) -> NDArray[np.float64]:
        m = up @ _matrix(xf_cache.GetLocalToWorldTransform(prim))
        m[:3, 3] *= mpu
        return m

    prims = list(stage.Traverse(Usd.TraverseInstanceProxies()))
    bodies = {p.GetPath(): p for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    if not bodies:
        raise ValueError(f"{path}: no rigid bodies")

    # joints: body0 = parent, body1 = child
    joints: dict[Sdf.Path, Joint] = {}
    for p in prims:
        if not p.IsA(UsdPhysics.Joint):
            continue
        j = UsdPhysics.Joint(p)
        b0 = [t for t in j.GetBody0Rel().GetTargets() if t in bodies]
        b1 = [t for t in j.GetBody1Rel().GetTargets() if t in bodies]
        if b1 and b0:
            joints[b1[0]] = (b0[0], p)
    roots = [b for b in bodies if b not in joints]

    # meshes -> per (body, kind, colour) triangle soups in body coordinates
    body_frame = {b: _rigid(world(bodies[b])) for b in bodies}
    soups = _collect_meshes(prims, body_frame, world)
    # build the MuJoCo tree
    spec = mujoco.MjSpec()
    spec.modelname = path.stem
    spec.compiler.degree = False
    spec.compiler.inertiafromgeom = mujoco.mjtInertiaFromGeom.mjINERTIAFROMGEOM_FALSE
    children: dict[Sdf.Path, list[Sdf.Path]] = {}
    for child, (parent, _) in joints.items():
        children.setdefault(parent, []).append(child)
    mesh_count = [0]
    names: set[str] = set()

    def add_body(parent_mj: mujoco.MjsBody, parent_frame: NDArray[np.float64], b: Sdf.Path) -> None:
        frame = body_frame[b]
        rel = np.linalg.inv(parent_frame) @ frame
        name = bodies[b].GetName()
        if name == "world" or name in names:  # MuJoCo reserves "world"; body names must be unique
            name = f"{name}_{len(names)}"
        names.add(name)
        mj_body = parent_mj.add_body(name=name, pos=rel[:3, 3], quat=_quat_wxyz(rel[:3, :3]))
        mj_body.mass, mj_body.inertia, mj_body.explicitinertial = 1.0, [1e-2, 1e-2, 1e-2], True
        if b in joints:
            _add_joint(mj_body, joints[b], b, body_frame, mpu)
        _add_geoms(spec, mj_body, b, soups, mesh_count)
        for c in children.get(b, []):
            add_body(mj_body, frame, c)

    for r in roots:
        add_body(spec.worldbody, np.eye(4), r)
    return spec


def load_hf(source: str) -> mujoco.MjSpec:
    """source = "<owner>/<dataset>/<path to root usd>" (see module docstring)."""
    owner, dataset, rel = source.split("/", 2)
    return spec_from_usd(ensure_hf_asset(owner, dataset, rel))
