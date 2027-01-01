"""Export a clean, training-ready JSONL manifest with deterministic robot-level train/val/test splits.

    uv run vdki-export-manifest --run run_01 --photos run_01_composite
    uv run vdki-export-manifest --run run_01 --photos run_01_flux --only-sam-ok

Robot-level splitting guarantees that validation and test robots are completely unseen during training,
directly measuring cross-robot generalization as required by RKIM Part 1.

Labels are recomputed with the bisector rule in `vdki.dataset.labels`. Older `manifest.jsonl` files
use the previous forearm/flange pitch rule and stay untouched.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from vdki import dataset
from vdki.dataset.balance import capped_indices, relabel
from vdki.dataset.manifest import photo_row
from vdki.dataset.splits import assign_robot_splits


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="viewport run under data/viewports/")
    p.add_argument(
        "--photos", required=True, help="photo run under data/photos/ (e.g. run_01_composite or run_01_flux)"
    )
    p.add_argument("--out", type=Path, help="output JSONL path (default: data/photos/<photos>/manifest_bisector.jsonl)")
    p.add_argument("--only-sam-ok", action="store_true", help="keep only samples where <id>_check.json has ok=true")
    p.add_argument("--drop-ambiguous", action="store_true", help="exclude samples close to a label threshold")
    p.add_argument("--max-per-robot-class", type=int, help="randomly cap each (robot, class) group for a balanced set")
    p.add_argument("--val-frac", type=float, default=0.12)
    p.add_argument("--test-frac", type=float, default=0.12)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    vp_dir = dataset.viewport_dir(args.run)
    ph_dir = dataset.photo_dir(args.photos)
    out_path = args.out or (ph_dir / "manifest_bisector.jsonl")

    # First pass: collect available samples and unique robots
    entries = []
    robots_seen: set[str] = set()
    for sid in dataset.list_ids(vp_dir):
        vf = dataset.viewport_files(args.run, sid)
        pf = dataset.photo_files(args.photos, sid)
        if not pf["image"].exists() or not vf["meta"].exists():
            continue
        vmeta = dataset.read_json(vf["meta"])
        check = dataset.read_json(pf["check"]) if pf["check"].exists() else None
        if args.only_sam_ok and not (check and check.get("ok")):
            continue
        pl = relabel(vmeta)
        if args.drop_ambiguous and pl.get("ambiguous"):
            continue
        robots_seen.add(vmeta["robot"])
        entries.append((sid, vmeta, check, pl))

    if args.max_per_robot_class:
        groups = [(vmeta["robot"], f"{pl['elbow']}_{pl['wrist']}") for _, vmeta, _, pl in entries]
        entries = [entries[i] for i in capped_indices(groups, args.max_per_robot_class, args.seed)]

    # Split all viewport robots before filtering so every photo run uses the same splits.
    all_robots = sorted(
        {dataset.read_json(dataset.viewport_files(args.run, sid)["meta"])["robot"] for sid in dataset.list_ids(vp_dir)}
    )
    splits = assign_robot_splits(all_robots, args.val_frac, args.test_frac, args.seed)

    split_counts: Counter[str] = Counter()
    combo_counts: Counter[str] = Counter()
    amb_count = 0
    rows = []
    for sid, vmeta, check, pl in entries:
        combo = f"{pl['elbow']}_{pl['wrist']}"
        split = splits[vmeta["robot"]]
        split_counts[split] += 1
        combo_counts[combo] += 1
        amb_count += int(bool(pl.get("ambiguous")))
        rows.append(photo_row(args.run, args.photos, sid, split, vmeta, pl, check))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    summary = {
        "run": args.run,
        "photos": args.photos,
        "total_samples": len(rows),
        "robots_in_manifest": len(robots_seen),
        "ambiguous_samples": amb_count,
        "split_sample_counts": dict(split_counts),
        "split_robots": {s: sorted([r for r, sp in splits.items() if sp == s]) for s in ("train", "val", "test")},
        "combo_counts": dict(sorted(combo_counts.items())),
    }
    summary_path = out_path.with_name(out_path.stem + "_summary.json")
    dataset.write_json(summary_path, summary)
    print(f"Exported {len(rows)} rows ({len(robots_seen)} robots, {amb_count} ambiguous) -> {out_path}")
    print(
        f"Splits: {dict(split_counts)} | Robots per split: "
        f"train={len(summary['split_robots']['train'])}, "
        f"val={len(summary['split_robots']['val'])}, "
        f"test={len(summary['split_robots']['test'])}"
    )
    print(f"Classes: {dict(sorted(combo_counts.items()))}")


if __name__ == "__main__":
    main()
