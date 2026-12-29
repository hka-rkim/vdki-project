"""Fields consumed by the pipeline from per-sample JSON files."""

from typing import TypedDict


class Camera(TypedDict):
    pos: list[float]
    forward: list[float]
    up: list[float]
    frustum: dict[str, float]
    fovy_deg: float
    image_size: list[int]


class PoseLabels(TypedDict):
    elbow: str
    wrist: str
    elbow_id: int
    wrist_id: int
    multilabel_4: list[int]
    none_of_these: bool
    upper_pitch_deg: float
    forearm_pitch_deg: float
    flange_pitch_deg: float
    elbow_bend_deg: float
    wrist_bend_deg: float
    elbow_bisector_pitch_deg: float
    wrist_bisector_pitch_deg: float
    elbow_ambiguous: bool
    wrist_ambiguous: bool
    ambiguous: bool


class Mount(TypedDict, total=False):
    type: str
    height: float
    radius: float
    thickness: float
    half_xy: list[float]
    offset_xy: list[float]
    rgb: list[float]


class Tool(TypedDict, total=False):
    type: str
    scale: float
    rgb: list[float]
    roll_rad: float
    opening: float
    source: str


class CameraSampling(TypedDict, total=False):
    mode: str
    fovy_deg: float
    elevation_deg: float
    height_above_floor: float


class Metadata(TypedDict, total=False):
    robot: str
    reach: float
    joint_names: list[str]
    mount: Mount
    tool: Tool
    render: dict[str, str]
    camera: Camera
    camera_sampling: CameraSampling
    keypoint_names: list[str]
    keypoints_px: list[list[float]]
    keypoints_3d: list[list[float]]
    forearm_end_3d: list[float]
    flange_axis_3d: list[float]
    bbox_xyxy: list[int] | None
    pose_labels: PoseLabels
    mode: str
    attempt: int
    variables: dict[str, str]
    seconds: float
    ok: bool
    iou: float
    recall: float
    precision: float
    centroid_shift: float
    background_flat: float
