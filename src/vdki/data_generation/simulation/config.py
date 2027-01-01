"""Simulation settings and sampled scene parameters. Lengths are in metres."""

from typing import TypedDict


class JointSettings(TypedDict):
    max_abs: float
    margin: float
    typical_fraction: float
    typical: dict[str, float]
    min_tool_height: float


class Weights(TypedDict, total=False):
    small_weights: dict[str, float]
    big_weights: dict[str, float]
    weights: dict[str, float]
    colours: list[list[float]]


class ToolSettings(Weights, total=False):
    small_max_reach: float
    cad: dict[str, str]


type Interval = list[float]


class Dimensions(TypedDict, total=False):
    height: Interval
    scale: Interval
    half_x: Interval
    half_y: Interval
    thickness: float
    max_reach: float


class MountSettings(Weights, total=False):
    no_floor_for_small: bool
    table: Dimensions
    plate: Dimensions
    pedestal: Dimensions
    pedestal_round: Dimensions


class CameraSettings(TypedDict):
    eye_fraction: float
    fovy: Interval
    distance: Interval
    lookat_jitter: float
    azimuth: Interval
    eye_height: Interval
    elevation: Interval
    elevation_clip: Interval
    horizon_in_frame: bool
    min_eye_height: float


class Lighting(TypedDict, total=False):
    env: str
    ibl_intensity: float
    key_intensity: float
    fill_ratio: float
    roughness: float
    shadow_softness: float


class RenderSettings(Lighting, total=False):
    engine: str
    envs: list[str]


class RobotDescription(TypedDict, total=False):
    source: str
    paint: list[float]
    base_paint: list[float]
    flange_paint: list[float]
    builtin_tool: bool


class SimulationConfig(TypedDict, total=False):
    seed: int
    image: dict[str, int]
    render: RenderSettings
    mount: MountSettings
    tool: ToolSettings
    camera: CameraSettings
    checks: dict[str, float]
    joints: JointSettings
    max_attempts: int
    samples_per_robot: int
    robots: dict[str, str | RobotDescription]
