"""Reconstruct the colleague's Blender poses in metres, x right, y forward, z up."""

import csv
import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .labels import NEUTRAL_MAX_DEG, bisector_pitch_deg, label_pose
from .models import PoseLabels
from .storage import photo_dir

type Vector = NDArray[np.float64]
type Record = dict[str, str]

# Additional conservatism for projected points with rounded depth and lens distortion.
MARGIN_DEG = 4.0
MAX_ELBOW_ERROR = 5.0
MIN_SIZE = 150
MAX_OCCLUSION = 0.15
# Offset wrists identified by the J6-to-tip axis and checked against J5 bend.
OFFSET = {
    "fanuc_m710ic_12l",
    "fanuc_m710ic_50e",
    "fanuc_m10_8_20d",
    "fanuc_m20_25_18d",
    "fanuc_m10_10_16d",
    "fanuc_m10_12_14d",
    "fanuc_m20_12_23d",
    "fanuc_cr_50f_16b",
    "motoman_hc10",
    "fanuc_m10_16_11d",
}
ALIASES = {
    "ur10e_sr": "ur10e",
    "ur10": "ur10e",
    "ur5": "ur5e",
    "ur3": "ur3e",
    "fanuc_cr_50f_16b": "fanuc_cr50f",
    "kuka_kr6r900sixx": "kuka_kr6_r900_sixx",
}


@dataclass(frozen=True)
class BlenderPhoto:
    path: Path
    robot: str
    box: tuple[int, int, int, int]
    points: list[list[float]]
    labels: PoseLabels
    links: Vector


def reconstruct(row: Record, joint: str) -> Vector:
    """Invert the horizontal field of view, then undo camera elevation."""
    width, height = float(row["width"]), float(row["height"])
    focal = width / 2 / math.tan(math.radians(float(row["cam_fov_deg"])) / 2)
    elevation = math.radians(float(row["cam_elevation_deg"]))
    depth = float(row[joint + "_depth"])
    x = (float(row[joint + "_u"]) - width / 2) / focal * depth
    v = (height / 2 - float(row[joint + "_v"])) / focal * depth
    c, s = math.cos(elevation), math.sin(elevation)
    return np.array([x, depth * c + v * s, v * c - depth * s])


def convert(row: Record) -> BlenderPhoto | None:
    robot = row["robot"]
    joints = ("j2", "j3", "j5", "flange")
    if any(row[j + "_vis"] != "1" for j in joints) or float(row["occlusion"]) > MAX_OCCLUSION:
        return None
    x, y, w, h = (int(float(row["bbox_" + k])) for k in ("x", "y", "w", "h"))
    if max(w, h) < MIN_SIZE:
        return None
    shoulder, elbow, wrist, tip = (reconstruct(row, j) for j in joints)
    end = reconstruct(row, "j4") if robot.startswith("ur") else wrist
    origin = reconstruct(row, "j6") if robot in OFFSET else wrist
    links = np.stack([elbow - shoulder, end - elbow, tip - origin])
    norms = np.linalg.norm(links, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms <= 0).any():
        return None
    links /= norms
    labels = label_pose(np.stack([np.zeros(3), shoulder, elbow, wrist, tip]), end, tip - origin)
    if (
        not robot.startswith("ur")
        and abs(bisector_pitch_deg(links[0], links[1]) - float(row["elbow_score_deg"])) > MAX_ELBOW_ERROR
    ):
        return None
    angles = (
        labels["elbow_bend_deg"],
        labels["wrist_bend_deg"],
        labels["elbow_bisector_pitch_deg"],
        labels["wrist_bisector_pitch_deg"],
    )
    if any(abs(abs(angle) - NEUTRAL_MAX_DEG) < MARGIN_DEG for angle in angles):
        return None
    # J1 is not the base. The keypoint loss masks points outside the crop.
    points = [[-1e6, -1e6]] + [[float(row[j + "_u"]), float(row[j + "_v"])] for j in joints]
    path = photo_dir("blender_render") / "images" / (row["image_id"] + ".png")
    return BlenderPhoto(path, robot, (x, y, x + w, y + h), points, labels, links)


def training_photos(held: set[str]) -> Iterator[BlenderPhoto]:
    """Ignore the original image split and exclude every reserved robot, including aliases."""
    with (photo_dir("blender_render") / "annotations.csv").open() as stream:
        for row in csv.DictReader(stream):
            robot = row["robot"]
            if robot in held or ALIASES.get(robot, robot.replace("motoman_", "yaskawa_")) in held:
                continue
            photo = convert(row)
            if photo is not None:
                yield photo
