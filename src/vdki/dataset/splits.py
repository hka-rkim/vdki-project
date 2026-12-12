"""Reproducible robot splits shared by all photo variants."""

from collections import defaultdict

import numpy as np

MAX_SMALL_GROUP_SIZE = 2

MAKERS = (
    "fanuc",
    "kuka",
    "abb",
    "ur",
    "yaskawa",
    "comau",
    "staubli",
    "mecademic",
    "addverb",
    "standardbots",
    "franka",
)


def robot_maker(name: str) -> str:
    for m in MAKERS:
        if name.startswith(m):
            return m
    return name.split("_", 1)[0]


def assign_robot_splits(
    robots: list[str], val_frac: float = 0.12, test_frac: float = 0.12, seed: int = 42
) -> dict[str, str]:
    """Split by robot, stratifying makers with at least three models."""
    rng = np.random.default_rng(seed)
    by_maker: dict[str, list[str]] = defaultdict(list)
    for r in sorted(robots):
        by_maker[robot_maker(r)].append(r)

    splits: dict[str, str] = {}
    singles: list[str] = []
    for _maker, group in sorted(by_maker.items()):
        order = list(group)
        rng.shuffle(order)
        n = len(order)
        if n <= MAX_SMALL_GROUP_SIZE:
            singles.extend(order)
            continue
        n_test = max(1, int(round(n * test_frac)))
        n_val = max(1, int(round(n * val_frac)))
        if n_test + n_val >= n:
            n_val = 1
            n_test = max(0, n - 2)
        for r in order[:n_test]:
            splits[r] = "test"
        for r in order[n_test : n_test + n_val]:
            splits[r] = "val"
        for r in order[n_test + n_val :]:
            splits[r] = "train"

    # Distribute small maker groups (1-2 robots like Mecademic, Franka) mostly to train
    rng.shuffle(singles)
    for i, r in enumerate(singles):
        splits[r] = "train" if i < max(1, len(singles) - 1) else "val"
    return splits
