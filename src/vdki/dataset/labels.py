"""Automatic pose classification labels (RKIM Part 1) derived from 3D joint geometry.

Semantic keypoint order (world z-up coordinates, metres):
  0: base, 1: shoulder (J2), 2: elbow (J3), 3: wrist (J5), 4: flange_tip

Physical forearm vector:
  On spherical-wrist industrial robots (FANUC, KUKA, ABB, Yaskawa, Comau, Staubli),
  forearm_end == wrist (J5). On offset-wrist cobots (UR, Standard Bots), forearm_end is
  J4 (wrist_1) at the physical end of the forearm tube (pass `forearm_end_3d`).
  NOTE: The 5 keypoints fed to a Keypoint-Net stay identical across all robots (using J5);
  `forearm_end_3d` only refines the ground-truth forearm pitch label on offset-wrist cobots.

Geometric definition (user-approved +-10 deg threshold):
  - Ellbogen OBEN  (elbow="up"):   forearm points DOWN (pitch <= -10°) AND elbow is bent
                                   over the top (bend >= 20°, forearm slopes lower than upper arm).
  - Ellbogen UNTEN (elbow="down"): forearm points UP   (pitch >= +10°) AND elbow is bent
                                   underneath in a V-shape (bend >= 20°, forearm slopes higher than upper arm;
                                   straight vertical arms without an elbow bend remain neutral).
  - Handgelenk OBEN  (wrist="up"):   flange points DOWN (pitch <= -10°).
  - Handgelenk UNTEN (wrist="down"): flange points UP   (pitch >= +10°).
  - Nichts davon: both elbow == "none" and wrist == "none" (|pitch| <= 5° or straight elbow).

Borderline poses inside the dead-zones (pitch 5°..10° or elbow bend 12°..20°) are flagged
`ambiguous=True` so training loaders can exclude ambiguous boundary examples.
"""

import math

import numpy as np
from numpy.typing import NDArray

from .models import PoseLabels

SEMANTIC_KEYPOINTS = ("base", "shoulder", "elbow", "wrist", "flange_tip")
MIN_LINK_LENGTH = 1e-8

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


def label_pose(
    keypoints_3d: NDArray[np.float64] | list[list[float]],
    forearm_end_3d: NDArray[np.float64] | list[float] | None = None,
    flange_dir_3d: NDArray[np.float64] | list[float] | None = None,
    neutral_max_deg: float = 5.0,
    active_min_deg: float = 10.0,
    elbow_bend_neutral: float = 12.0,
    elbow_bend_active: float = 20.0,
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

    mid_pitch = 0.5 * (neutral_max_deg + active_min_deg)
    mid_bend = 0.5 * (elbow_bend_neutral + elbow_bend_active)

    # --- Elbow classification ---
    # Requires a clear vertical slope of the forearm AND a genuine convex bend at the elbow:
    #   up   ("OBEN"):  forearm slopes down AND lower than upper arm (elbow sits at top peak)
    #   down ("UNTEN"): forearm slopes up   AND higher than upper arm (elbow sits in bottom V-valley)
    elbow_amb = False
    if fore_pitch <= -active_min_deg and elbow_bend >= elbow_bend_active and fore_pitch < upper_pitch - 8.0:
        elbow = "up"
    elif fore_pitch >= active_min_deg and elbow_bend >= elbow_bend_active and fore_pitch > upper_pitch + 8.0:
        elbow = "down"
    elif abs(fore_pitch) <= neutral_max_deg or elbow_bend <= elbow_bend_neutral:
        elbow = "none"
    else:
        elbow_amb = True
        if fore_pitch <= -mid_pitch and elbow_bend >= mid_bend and fore_pitch < upper_pitch:
            elbow = "up"
        elif fore_pitch >= mid_pitch and elbow_bend >= mid_bend and fore_pitch > upper_pitch:
            elbow = "down"
        else:
            elbow = "none"

    # --- Wrist classification (purely by flange direction: down -> "up"/OBEN, up -> "down"/UNTEN) ---
    wrist_amb = False
    if flange_pitch <= -active_min_deg:
        wrist = "up"
    elif flange_pitch >= active_min_deg:
        wrist = "down"
    elif abs(flange_pitch) <= neutral_max_deg:
        wrist = "none"
    else:
        wrist_amb = True
        wrist = "up" if flange_pitch <= -mid_pitch else ("down" if flange_pitch >= mid_pitch else "none")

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
