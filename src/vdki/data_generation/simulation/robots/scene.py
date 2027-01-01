"""Scene geometry, lights and materials for the viewport renderer."""

import mujoco
import numpy as np
from numpy.typing import NDArray

from vdki.data_generation.simulation.config import (
    Lighting,
)

from .robot import MAX_VISUAL_GROUP, MOUNT_BOX_GEOMS, MOUNT_CYL_GEOMS, TOOL_BOX_GEOMS, TOOL_CYL_GEOMS


def _add_viewport_scene(spec: mujoco.MjSpec, width: int, height: int) -> None:
    """Grey grid floor, soft light and a plain background, roughly like a DCC viewport."""
    spec.add_texture(
        name="vdki_grid",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        width=512,
        height=512,
        rgb1=[0.52, 0.52, 0.52],
        rgb2=[0.52, 0.52, 0.52],
        mark=mujoco.mjtMark.mjMARK_EDGE,
        markrgb=[0.42, 0.42, 0.42],
    )
    spec.add_texture(
        name="vdki_sky",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        width=256,
        height=256,
        rgb1=[0.62, 0.62, 0.62],
        rgb2=[0.45, 0.45, 0.45],
    )
    mat = spec.add_material(name="vdki_grid", texrepeat=[1, 1], texuniform=True, reflectance=0.0)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "vdki_grid"
    floor = spec.worldbody.add_body(name="vdki_floor", mocap=True)  # moved down under pedestals and tables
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
    spec.worldbody.add_light(
        name="vdki_key",
        pos=[1.5, -1.5, 3.0],
        dir=[-0.4, 0.4, -1.0],
        castshadow=True,
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        diffuse=[0.7, 0.7, 0.7],
    )
    spec.worldbody.add_light(
        name="vdki_fill",
        pos=[-2.0, 2.0, 2.5],
        dir=[0.5, -0.5, -1.0],
        castshadow=False,
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        diffuse=[0.3, 0.3, 0.3],
    )
    spec.visual.global_.offwidth = width
    spec.visual.global_.offheight = height
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    spec.visual.headlight.diffuse = [0.3, 0.3, 0.3]
    spec.visual.quality.shadowsize = 4096
    spec.visual.map.shadowclip = 4.0  # directional shadow frustum vs. model extent; 1.0 gives shadow acne


def _add_filament_look(spec: mujoco.MjSpec, look: Lighting) -> None:
    """Physically based lighting for the Filament renderer (the classic renderer ignores all of it): an industrial
    hall panorama as skybox + image-based light, photometric key/fill lights with soft shadows."""
    from vdki.data_generation.environment import ensure_envmap

    spec.delete(spec.texture("vdki_sky"))
    spec.add_texture(name="vdki_env", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, cubefiles=ensure_envmap(look["env"]))
    spec.worldbody.add_light(
        name="vdki_ibl",
        type=mujoco.mjtLightType.mjLIGHT_IMAGE,
        texture="vdki_env",
        intensity=look["ibl_intensity"],
    )
    for light in spec.lights:
        if light.name == "vdki_key":
            light.intensity, light.bulbradius = look["key_intensity"], look["shadow_softness"]
        elif light.name == "vdki_fill":
            light.intensity = look["key_intensity"] * look["fill_ratio"]
    spec.add_material(name="vdki_paint", rgba=[1, 1, 1, 1], roughness=look["roughness"], metallic=0.0)
    spec.add_text(name="filament.shadows.type", data="pcss")


def _apply_paint_material(model: mujoco.MjModel, robot_geoms: NDArray[np.int64], look: Lighting) -> None:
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
    """Recolour the fixed base body (e.g. matte dark KUKA pedestal base under an orange arm)."""
    first = int(model.jnt_bodyid[joint_ids[0]])
    base_body = int(model.body_parentid[first])
    if base_body != 0:
        _paint_body(model, base_body, rgb)


def _paint_flange(model: mujoco.MjModel, joint_ids: list[int], rgb: list[float]) -> None:
    """Recolour the body turned by the last joint: real tool flanges are bare metal or black, not painted."""
    _paint_body(model, int(model.jnt_bodyid[joint_ids[-1]]), rgb)


def _paint_body(model: mujoco.MjModel, body: int, rgb: list[float]) -> None:
    for g in range(model.ngeom):
        if model.geom_bodyid[g] != body or model.geom_group[g] > MAX_VISUAL_GROUP:
            continue
        if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("vdki_"):
            continue
        model.geom_rgba[g, :3] = rgb
