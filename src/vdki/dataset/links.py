"""Directions of the three robot links that decide the pose labels, seen from the camera."""

import numpy as np
from numpy.typing import NDArray

from .models import Metadata

LINK_NAMES = ("upper_arm", "forearm", "flange")


def link_directions(meta: Metadata) -> NDArray[np.float64]:
    """Unit vectors of upper arm, forearm and flange axis, shape (3, 3).

    Axes: x = image right, y = horizontal viewing direction, z = up against gravity. The label rule
    depends only on elevation, so it gives the same result in this frame and in world coordinates."""
    points = np.asarray(meta["keypoints_3d"], dtype=float)
    links = np.stack(
        [
            points[2] - points[1],
            np.asarray(meta["forearm_end_3d"], dtype=float) - points[2],
            np.asarray(meta["flange_axis_3d"], dtype=float),
        ]
    )
    up = np.array([0.0, 0.0, 1.0])
    right = np.cross(np.asarray(meta["camera"]["forward"], dtype=float), np.asarray(meta["camera"]["up"], dtype=float))
    right[2] = 0.0
    right /= np.linalg.norm(right)
    frame = np.stack([right, np.cross(up, right), up])
    directions: NDArray[np.float64] = links @ frame.T
    return directions / np.linalg.norm(directions, axis=1, keepdims=True)
