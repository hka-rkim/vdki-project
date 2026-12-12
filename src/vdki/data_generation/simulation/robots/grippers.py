"""Load real manufacturer CAD robot grippers from OpenUSD (NVIDIA SimReady Central on Hugging Face)
and attach them as reusable rigid mocap mesh groups in MuJoCo.

All curated grippers (Robotiq 2F-85, Hand-E, Hand-E C10, OnRobot RG2, 2FG14, SCHUNK EGU-50) are
authored with their mounting flange centered at (0, 0, 0) and fingers extending along +z.
"""

import functools
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
from numpy.typing import NDArray

from .urdf import MIN_MESH_VERTICES, VISUAL_GROUP
from .usd import (
    _material_rgb,
    _matrix,
    _triangles,
    ensure_hf_asset,
    material_parts,
)

DARK_MATERIAL_THRESHOLD = 0.12
MIN_FLANGE_OFFSET_M = -0.008
MAX_FLANGE_OFFSET_M = 0.003

HF = "hf:"


@dataclass
class GripperMesh:
    """Normalized visual triangle meshes of a CAD gripper, flange at z=0 pointing along +z."""

    parts: list[
        tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.float64]]
    ]  # (verts (N,3) f32, faces (M,3) i32, rgb (3,) f32)
    length: float  # z extent from flange face to fingertip (m)


def _lift_dark_usd_rgb(rgb: tuple[float, float, float]) -> NDArray[np.float64]:
    """USD authors dark polymer/anodized housings in linear RGB (~0.03-0.05), which renders near-Vantablack
    in MuJoCo Filament's sRGB color pipeline. Lift near-black housings gently to rich matte charcoal
    while leaving saturated brand accents (e.g. OnRobot/SCHUNK blue) and brushed metals untouched."""
    c = np.asarray(rgb, dtype=np.float32)
    if float(c.max()) < DARK_MATERIAL_THRESHOLD:
        # Linear -> gentle matte charcoal floor so 3D shading and edges stay legible
        c = np.clip(np.power(np.maximum(c, 0.0), 1.0 / 2.2) * 0.72, 0.15, 0.24)
    return np.clip(c, 0.0, 1.0).astype(np.float32)


@functools.lru_cache(maxsize=32)
def load_cad_gripper(source: str) -> GripperMesh:
    """Download (once) and extract normalized colored visual meshes from an `hf:...` SimReady USD gripper."""
    from pxr import Usd, UsdGeom, UsdShade

    if source.startswith(HF):
        owner, dataset, rel = source.removeprefix(HF).split("/", 2)
        path = ensure_hf_asset(owner, dataset, rel)
    else:
        path = Path(source)

    stage = Usd.Stage.Open(str(path))
    mpu = UsdGeom.GetStageMetersPerUnit(stage) or 1.0
    up = np.eye(4)
    if UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.y:
        up[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
    xf = UsdGeom.XformCache(Usd.TimeCode.Default())

    soups: dict[tuple[float, ...], list[tuple[NDArray[np.float64], NDArray[np.int64]]]] = {}
    z_min, z_max = float("inf"), float("-inf")
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        img = UsdGeom.Imageable(prim)
        purpose = img.ComputePurpose()
        if (
            purpose not in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render)
            or img.ComputeVisibility() == UsdGeom.Tokens.invisible
        ):
            continue
        mesh = UsdGeom.Mesh(prim)
        pts = np.asarray(mesh.GetPointsAttr().Get() or [], dtype=float)
        if len(pts) < MIN_MESH_VERTICES:
            continue
        m = up @ _matrix(xf.GetLocalToWorldTransform(prim))
        m[:3, 3] *= mpu
        pts_w = pts @ (m[:3, :3].T * mpu) + m[:3, 3]
        z_min = min(z_min, float(pts_w[:, 2].min()))
        z_max = max(z_max, float(pts_w[:, 2].max()))

        for sub_prim, ids in material_parts(mesh, prim):
            mat = UsdShade.MaterialBindingAPI(sub_prim).ComputeBoundMaterial()[0]
            rgb = (_material_rgb(mat) if mat else None) or (0.7, 0.7, 0.7)
            rgb_lifted = _lift_dark_usd_rgb(rgb)
            # Quantize to 0.05 steps so matching parts merge into ~4-8 clean meshes per gripper
            key = tuple(np.round(rgb_lifted * 20.0) / 20.0)
            tris = _triangles(mesh, ids)
            if len(tris):
                det = float(np.linalg.det(m[:3, :3]))
                left_handed = mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded
                if (det < 0.0) ^ left_handed:
                    tris = tris[:, [0, 2, 1]]
                soups.setdefault(key, []).append((pts_w, tris))

    if not soups:
        raise ValueError(f"{path}: no visible meshes found in CAD gripper USD")

    return _assemble_gripper(soups, z_min, z_max)


def _assemble_gripper(
    soups: dict[tuple[float, ...], list[tuple[NDArray[np.float64], NDArray[np.int64]]]], z_min: float, z_max: float
) -> GripperMesh:
    # Shift slightly if flange face is offset from z = 0 so it always seats flush against the robot flange
    z_shift = -z_min if (z_min < MIN_FLANGE_OFFSET_M or z_min > MAX_FLANGE_OFFSET_M) else 0.0
    parts: list[tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.float64]]] = []
    for key, items in soups.items():
        vs, fs, off = [], [], 0
        for pts_w, tris in items:
            if z_shift != 0.0:
                pts_w = pts_w.copy()
                pts_w[:, 2] += z_shift
            vs.append(pts_w)
            fs.append(tris + off)
            off += len(pts_w)
        verts = np.concatenate(vs)
        faces = np.concatenate(fs)
        used_v = np.unique(faces)
        remap = np.full(len(verts), -1, dtype=np.int32)
        remap[used_v] = np.arange(len(used_v), dtype=np.int32)
        parts.append(
            (
                verts[used_v].astype(np.float32),
                remap[faces].astype(np.int32),
                np.asarray(key, dtype=np.float32),
            )
        )

    return GripperMesh(parts=parts, length=max(0.05, float(z_max + z_shift)))


def add_cad_grippers_to_spec(
    spec: mujoco.MjSpec, cad_sources: dict[str, str], scale: float
) -> tuple[dict[str, list[str]], dict[str, float]]:
    """Attach scaled CAD grippers as hidden mocap bodies to `spec`.
    Returns (geom_names_by_tool, scaled_length_by_tool)."""
    geom_names: dict[str, list[str]] = {}
    lengths: dict[str, float] = {}
    for name, source in cad_sources.items():
        asset = load_cad_gripper(source)
        body = spec.worldbody.add_body(name=f"vdki_cad_{name}", mocap=True, pos=[0, 0, -0.05])
        gnames: list[str] = []
        for pi, (verts, faces, rgb) in enumerate(asset.parts):
            mname = f"vdki_cad_{name}_m{pi}"
            gname = f"vdki_cad_{name}_g{pi}"
            scaled_v = (verts * float(scale)).reshape(-1).tolist()
            spec.add_mesh(
                name=mname,
                uservert=scaled_v,
                userface=faces.reshape(-1).tolist(),
                inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL,
            )
            body.add_geom(
                name=gname,
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=mname,
                group=VISUAL_GROUP,
                contype=0,
                conaffinity=0,
                rgba=[*rgb.tolist(), 1.0],
            )
            gnames.append(gname)
        geom_names[name] = gnames
        lengths[name] = float(asset.length * scale)
    return geom_names, lengths
