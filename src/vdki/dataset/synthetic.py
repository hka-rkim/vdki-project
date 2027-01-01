"""Combine production renders without counting the same pose once per appearance."""

import filecmp
import json
import random
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path

from .balance import relabel
from .labels import ALL_CLASS_COMBOS
from .manifest import photo_row
from .splits import assign_robot_splits
from .storage import list_ids, photo_dir, photo_files, read_json, viewport_dir, viewport_files, write_json

type Row = dict[str, object]
type Groups = dict[tuple[str, str], dict[str, list[int]]]


def group_rows(rows: list[Row]) -> Groups:
    groups: Groups = {}
    for i, row in enumerate(rows):
        key = str(row["robot"]), str(row["combo_class"])
        pose = json.dumps([row["keypoints_3d"], row["keypoints_px"], row["angles"]], sort_keys=True)
        groups.setdefault(key, {}).setdefault(pose, []).append(i)
    for robot in {key[0] for key in groups}:
        for e, w in ALL_CLASS_COMBOS:
            if (robot, f"{e}_{w}") not in groups:
                raise ValueError(f"Missing combination for {robot}: {e}_{w}")
    return groups


def balanced_indices(groups: Groups, seed: int) -> list[int]:
    """Choose one appearance per pose, capped at the smallest robot/class group."""
    rng = random.Random(seed)
    limit = min(map(len, groups.values()))
    picked: list[int] = []
    for key in sorted(groups):
        poses = [rng.sample(indices, len(indices)) for indices in groups[key].values()]
        rng.shuffle(poses)
        picked.extend(variants[0] for variants in poses[:limit])
    rng.shuffle(picked)
    return picked


def candidates(runs: list[str]) -> Iterator[Row]:
    ids = {run: list_ids(viewport_dir(run)) for run in runs}
    populations = [
        {read_json(viewport_files(run, sid)["meta"])["robot"] for sid in samples} for run, samples in ids.items()
    ]
    if not populations or not populations[0] or any(p != populations[0] for p in populations):
        raise ValueError("Expected complete runs with identical robot populations")
    splits = assign_robot_splits(sorted(populations[0]))
    seen: dict[tuple[str, int], list[Path]] = defaultdict(list)
    for run, samples in ids.items():
        for sid in samples:
            meta = read_json(viewport_files(run, sid)["meta"])
            labels = relabel(meta)
            if labels["ambiguous"]:
                continue
            for kind in ("composite", "flux"):
                photos = f"{run}_{kind}"
                files = photo_files(photos, sid)
                if not files["image"].is_file():
                    continue
                check = read_json(files["check"]) if files["check"].is_file() else None
                if kind == "flux" and not (check and check.get("ok")):
                    continue
                image = files["image"]
                same_size = seen[meta["robot"], image.stat().st_size]
                if any(filecmp.cmp(image, previous, shallow=False) for previous in same_size):
                    continue
                same_size.append(image)
                row = photo_row(run, photos, sid, splits[meta["robot"]], meta, labels, check)
                row["id"] = f"{photos}_{sid}"
                yield row


def write_rows(path: Path, rows: list[Row]) -> None:
    with path.open("w") as stream:
        for row in rows:
            print(json.dumps(row), file=stream)


def consolidate(runs: list[str], seed: int) -> None:
    if len(set(runs)) != len(runs):
        raise ValueError("Duplicate run")
    root = photo_dir("synthetic")
    root.mkdir(exist_ok=True)
    by_split: dict[str, list[Row]] = defaultdict(list)
    for row in candidates(runs):
        by_split[str(row["split"])].append(row)
    balanced = []
    summary: Row = {"runs": runs, "sampling_seed": seed, "split_seed": 42}
    reserve: list[Row] = []
    for split in ("train", "val", "test"):
        rows = by_split[split]
        groups = group_rows(rows)
        indices = balanced_indices(groups, seed)
        chosen = [rows[i] for i in indices]
        selected = set(indices)
        balanced.extend(chosen)
        reserve.extend(row for i, row in enumerate(rows) if i not in selected)
        summary[split] = {
            "images": len(rows),
            "poses": sum(map(len, groups.values())),
            "balanced": len(chosen),
            "reserve": len(rows) - len(chosen),
            "robots": sorted({r for r, _ in groups}),
            "classes": dict(Counter(str(row["combo_class"]) for row in chosen)),
        }
    write_rows(root / "manifest_balanced.jsonl", balanced)
    (root / "reserve").mkdir(exist_ok=True)
    write_rows(root / "reserve" / "manifest.jsonl", reserve)
    write_json(root / "summary.json", summary)
    print(json.dumps(summary, indent=2))


def held_robots(run: str, manifest: str) -> set[str]:
    """Reserve every validation and test robot across sources."""
    with (photo_dir(run) / manifest).open() as stream:
        return {row["robot"] for row in map(json.loads, stream) if row["split"] != "train"}
