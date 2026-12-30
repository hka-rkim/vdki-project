"""Count, fill and cap the nine (elbow, wrist) classes per robot, using the current label rule."""

from collections import Counter, defaultdict

import numpy as np

from .labels import ALL_CLASS_COMBOS, label_pose
from .models import Metadata, PoseLabels
from .storage import list_ids, read_json, viewport_dir, viewport_files

type ClassCombo = tuple[str, str]


def relabel(meta: Metadata) -> PoseLabels:
    """Label a stored viewport from its geometry: saved labels may follow an older rule."""
    return label_pose(
        meta["keypoints_3d"],
        forearm_end_3d=meta["forearm_end_3d"],
        flange_dir_3d=meta["flange_axis_3d"],
    )


def missing_classes(run: str, robots: list[str], per_class: int) -> dict[str, list[ClassCombo]]:
    """Per robot, one entry for every clear sample still missing to reach `per_class` in each class.

    Classes are interleaved so that an interrupted run stays roughly balanced."""
    counts: Counter[tuple[str, ClassCombo]] = Counter()
    for sid in list_ids(viewport_dir(run)):
        meta = read_json(viewport_files(run, sid)["meta"])
        labels = relabel(meta)
        if not labels["ambiguous"]:
            counts[meta["robot"], (labels["elbow"], labels["wrist"])] += 1
    return {
        robot: [
            combo for step in range(per_class) for combo in ALL_CLASS_COMBOS if counts[robot, combo] + step < per_class
        ]
        for robot in robots
    }


def capped_indices(groups: list[tuple[str, str]], limit: int, seed: int) -> list[int]:
    """Keep at most `limit` randomly chosen indices per (robot, class) group, in the original order."""
    members: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index, group in enumerate(groups):
        members[group].append(index)
    rng = np.random.default_rng(seed)
    kept: list[int] = []
    for _, indices in sorted(members.items()):
        kept.extend(int(i) for i in rng.permutation(indices)[:limit])
    return sorted(kept)
