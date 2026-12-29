"""Automatic pose classification labels (RKIM Part 1) derived from 3D joint geometry.

Semantic keypoint order (world z-up coordinates, metres):
  0: base, 1: shoulder (J2), 2: elbow (J3), 3: wrist (J5), 4: flange_tip

Physical forearm vector:
  On spherical-wrist industrial robots (FANUC, KUKA, ABB, Yaskawa, Comau, Staubli),
  forearm_end == wrist (J5). On offset-wrist cobots (UR, Standard Bots), forearm_end is
  J4 (wrist_1) at the physical end of the forearm tube (pass `forearm_end_3d`).
  NOTE: The 5 keypoints fed to a Keypoint-Net stay identical across all robots (using J5);
  `forearm_end_3d` only refines the ground-truth forearm pitch label on offset-wrist cobots.

Geometric definition (same rule as the Label Studio guides, for elbow and wrist alike):
  Extend both links beyond the joint and take the bisector of the two extensions
  (elbow: upper arm and forearm; wrist: forearm and flange axis).
  - OBEN  ("up"):   bisector points more than 10° above the horizontal.
  - UNTEN ("down"): bisector points more than 10° below the horizontal.
  - Neutral ("none"): bisector within 10° of the horizontal, or joint within 10° of straight.
  - Nichts davon: both elbow == "none" and wrist == "none".

Poses within 2.5° of a deciding threshold are flagged `ambiguous=True` so exports can exclude
them. The flag never changes the label itself.
"""

import math

import numpy as np
from numpy.typing import NDArray

from .models import PoseLabels

SEMANTIC_KEYPOINTS = ("base", "shoulder", "elbow", "wrist", "flange_tip")
MIN_LINK_LENGTH = 1e-8

NEUTRAL_MAX_DEG = 10.0  # bisector to horizontal, and joint bend from straight
AMBIGUOUS_MARGIN_DEG = 2.5

LABEL_TO_ID = {"none": 0, "up": 1, "down": 2}
ID_TO_LABEL = {v: k for k, v in LABEL_TO_ID.items()}

ALL_CLASS_COMBOS: list[tuple[str, str]] = [
    ("up", "none"),
    ("down", "none"),
    ("none", "up"),
    ("none", "down"),
    ("up", "up"),
    ("up", "down"),
    ("down", "up"),
    ("down", "down"),
    ("none", "none"),
]


def link_pitch_deg(vec: NDArray[np.float64]) -> float:
    """Elevation angle of a 3D link vector relative to the horizontal xy-plane, in [-90, +90] degrees.
    Positive = pointing up (+z), negative = pointing down (-z)."""
    v = np.asarray(vec, dtype=float)
    horiz = float(math.hypot(v[0], v[1]))
    if horiz == 0.0 and v[2] == 0.0:
        return 0.0
    return float(math.degrees(math.atan2(v[2], horiz)))


def bend_angle_deg(v_in: NDArray[np.float64], v_out: NDArray[np.float64]) -> float:
    """Joint bend angle in [0, 180] degrees: 0° = straight collinear continuation, 90° = right-angle bend."""
    a = np.asarray(v_in, dtype=float)
    b = np.asarray(v_out, dtype=float)
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < MIN_LINK_LENGTH or nb < MIN_LINK_LENGTH:
        return 0.0
    cos_a = float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))
    return float(math.degrees(math.acos(cos_a)))


def bisector_pitch_deg(v_in: NDArray[np.float64], v_out: NDArray[np.float64]) -> float:
    """Pitch of the bisector between both links extended beyond their shared joint.

    `v_in` points into the joint and `v_out` away from it, so the extensions are +v_in and -v_out."""
    a = np.asarray(v_in, dtype=float)
    b = np.asarray(v_out, dtype=float)
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < MIN_LINK_LENGTH or nb < MIN_LINK_LENGTH:
        return 0.0
    return link_pitch_deg(a / na - b / nb)


def classify_joint(bisector_pitch: float, bend: float) -> tuple[str, bool]:
    """Return the label of one joint and whether it lies close to a deciding threshold."""
    near_straight = abs(bend - NEUTRAL_MAX_DEG) < AMBIGUOUS_MARGIN_DEG
    near_horizontal = abs(abs(bisector_pitch) - NEUTRAL_MAX_DEG) < AMBIGUOUS_MARGIN_DEG
    if bend <= NEUTRAL_MAX_DEG:
        return "none", near_straight
    if abs(bisector_pitch) <= NEUTRAL_MAX_DEG:
        return "none", near_horizontal
    return ("up" if bisector_pitch > 0 else "down"), near_straight or near_horizontal


def label_pose(
    keypoints_3d: NDArray[np.float64] | list[list[float]],
    forearm_end_3d: NDArray[np.float64] | list[float] | None = None,
    flange_dir_3d: NDArray[np.float64] | list[float] | None = None,
) -> PoseLabels:
    """Compute RKIM static pose labels from the 5 semantic 3D keypoints (shape (5, 3))."""
    kp = np.asarray(keypoints_3d, dtype=float)
    if kp.shape != (5, 3):
        raise ValueError(f"Expected 5 semantic 3D keypoints with shape (5, 3), got {kp.shape}")

    f_end = kp[3] if forearm_end_3d is None else np.asarray(forearm_end_3d, dtype=float)
    v_upper = kp[2] - kp[1]  # shoulder -> elbow
    v_fore = f_end - kp[2]  # elbow -> forearm_end (J4 on offset cobots, J5/J6 otherwise)
    v_flange = (kp[4] - kp[3]) if flange_dir_3d is None else np.asarray(flange_dir_3d, dtype=float)

    upper_pitch = link_pitch_deg(v_upper)
    fore_pitch = link_pitch_deg(v_fore)
    flange_pitch = link_pitch_deg(v_flange)
    elbow_bend = bend_angle_deg(v_upper, v_fore)
    wrist_bend = bend_angle_deg(v_fore, v_flange)

    elbow_bisector = bisector_pitch_deg(v_upper, v_fore)
    wrist_bisector = bisector_pitch_deg(v_fore, v_flange)
    elbow, elbow_amb = classify_joint(elbow_bisector, elbow_bend)
    wrist, wrist_amb = classify_joint(wrist_bisector, wrist_bend)

    return {
        "elbow": elbow,
        "wrist": wrist,
        "elbow_id": LABEL_TO_ID[elbow],
        "wrist_id": LABEL_TO_ID[wrist],
        "multilabel_4": [
            int(elbow == "up"),
            int(elbow == "down"),
            int(wrist == "up"),
            int(wrist == "down"),
        ],
        "none_of_these": elbow == "none" and wrist == "none",
        "upper_pitch_deg": round(upper_pitch, 2),
        "forearm_pitch_deg": round(fore_pitch, 2),
        "flange_pitch_deg": round(flange_pitch, 2),
        "elbow_bend_deg": round(elbow_bend, 2),
        "wrist_bend_deg": round(wrist_bend, 2),
        "elbow_bisector_pitch_deg": round(elbow_bisector, 2),
        "wrist_bisector_pitch_deg": round(wrist_bisector, 2),
        "elbow_ambiguous": elbow_amb,
        "wrist_ambiguous": wrist_amb,
        "ambiguous": elbow_amb or wrist_amb,
    }


def short_label_text(pose_labels: PoseLabels) -> str:
    """Compact human-readable German label string for previews & inspection sheets."""
    parts = []
    if pose_labels["elbow"] == "up":
        parts.append("Ellb. OBEN")
    elif pose_labels["elbow"] == "down":
        parts.append("Ellb. UNTEN")
    if pose_labels["wrist"] == "up":
        parts.append("Handg. OBEN")
    elif pose_labels["wrist"] == "down":
        parts.append("Handg. UNTEN")
    txt = " + ".join(parts) if parts else "Nichts davon"
    if pose_labels.get("ambiguous"):
        txt += " (?)"
    return txt
