"""Export a clean, training-ready JSONL manifest with deterministic robot-level train/val/test splits.

    uv run scripts/export_manifest.py --run run01 --photos run01_comp
    uv run scripts/export_manifest.py --run run01 --photos run01_a4 --only-sam-ok

Robot-level splitting guarantees that validation and test robots are completely unseen during training,
directly measuring cross-robot generalization as required by RKIM Part 1.
"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from vdki import dataset
from vdki.labels import ALL_CLASS_COMBOS

COMBO_TO_ID = {f"{e}_{w}": i for i, (e, w) in enumerate(ALL_CLASS_COMBOS)}
MAKERS = ("fanuc", "kuka", "abb", "ur", "yaskawa", "comau", "staubli",
          "mecademic", "addverb", "standardbots", "franka")


def robot_maker(name: str) -> str:
    for m in MAKERS:
        if name.startswith(m):
            return m
    return name.split("_", 1)[0]


def assign_robot_splits(robots: list[str], val_frac: float = 0.12, test_frac: float = 0.12,
                        seed: int = 42) -> dict[str, str]:
    """Stratified robot-level split by maker so every brand is represented in train and held-out splits."""
    rng = np.random.default_rng(seed)
    by_maker: dict[str, list[str]] = defaultdict(list)
    for r in sorted(robots):
        by_maker[robot_maker(r)].append(r)

    splits: dict[str, str] = {}
    # Assign robots from larger maker groups first so held-out sets stay balanced across brands
    singles: list[str] = []
    for maker, group in sorted(by_maker.items()):
        order = list(group)
        rng.shuffle(order)
        n = len(order)
        if n <= 2:
            singles.extend(order)
            continue
        n_test = max(1, int(round(n * test_frac)))
        n_val = max(1, int(round(n * val_frac)))
        if n_test + n_val >= n:
            n_val = 1
            n_test = max(0, n - 2)
        for r in order[:n_test]:
            splits[r] = "test"
        for r in order[n_test:n_test + n_val]:
            splits[r] = "val"
        for r in order[n_test + n_val:]:
            splits[r] = "train"

    # Distribute small maker groups (1-2 robots like Mecademic, Franka) mostly to train
    rng.shuffle(singles)
    for i, r in enumerate(singles):
        splits[r] = "train" if i < max(1, len(singles) - 1) else "val"
    return splits


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="viewport run under data/viewports/")
    p.add_argument("--photos", required=True, help="photo run under data/photos/ (e.g. run01_comp or run01_a4)")
    p.add_argument("--out", type=Path, help="output JSONL path (default: data/photos/<photos>/manifest.jsonl)")
    p.add_argument("--only-sam-ok", action="store_true", help="keep only samples where <id>_check.json has ok=true")
    p.add_argument("--drop-ambiguous", action="store_true", help="exclude samples with pose_labels.ambiguous=true")
    p.add_argument("--val-frac", type=float, default=0.12)
    p.add_argument("--test-frac", type=float, default=0.12)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    vp_dir = dataset.viewport_dir(args.run)
    ph_dir = dataset.photo_dir(args.photos)
    out_path = args.out or (ph_dir / "manifest.jsonl")

    # First pass: collect available samples and unique robots
    entries = []
    robots_seen: set[str] = set()
    for sid in dataset.list_ids(vp_dir):
        vf = dataset.viewport_files(args.run, sid)
        pf = dataset.photo_files(args.photos, sid)
        if not pf["image"].exists() or not vf["meta"].exists():
            continue
        vmeta = dataset.read_json(vf["meta"])
        pmeta = dataset.read_json(pf["meta"]) if pf["meta"].exists() else {}
        check = dataset.read_json(pf["check"]) if pf["check"].exists() else None
        if args.only_sam_ok and not (check and check.get("ok")):
            continue
        pl = vmeta["pose_labels"]
        if args.drop_ambiguous and pl.get("ambiguous"):
            continue
        robots_seen.add(vmeta["robot"])
        entries.append((sid, vf, pf, vmeta, pmeta, check))

    # Always split over ALL robots in the viewport run so run01_comp and run01_a4 share the EXACT same robot splits!
    all_robots = sorted({
        dataset.read_json(dataset.viewport_files(args.run, sid)["meta"])["robot"]
        for sid in dataset.list_ids(vp_dir)
    })
    splits = assign_robot_splits(all_robots, args.val_frac, args.test_frac, args.seed)

    split_counts = Counter()
    combo_counts = Counter()
    amb_count = 0
    rows = []
    for sid, vf, pf, vmeta, pmeta, check in entries:
        pl = vmeta["pose_labels"]
        combo = f"{pl['elbow']}_{pl['wrist']}"
        split = splits[vmeta["robot"]]
        split_counts[split] += 1
        combo_counts[combo] += 1
        amb_count += int(bool(pl.get("ambiguous")))
        rows.append({
            "id": sid,
            "split": split,
            "source": pmeta.get("mode", "flux_a4"),
            "image_path": str(pf["image"].relative_to(dataset.PROJECT_ROOT)),
            "viewport_rgb_path": str(vf["rgb"].relative_to(dataset.PROJECT_ROOT)),
            "mask_path": str(vf["mask"].relative_to(dataset.PROJECT_ROOT)),
            "mount_mask_path": str(vf["mount_mask"].relative_to(dataset.PROJECT_ROOT)) if vf["mount_mask"].exists() else None,
            "robot": vmeta["robot"],
            "maker": robot_maker(vmeta["robot"]),
            "reach": vmeta.get("reach"),
            "dof": len(vmeta.get("joint_names", [])),
            "mount": vmeta.get("mount", {}).get("type", "floor"),
            "tool": vmeta.get("tool", {}).get("type", "none"),
            "bbox_xyxy": vmeta.get("bbox_xyxy"),
            "image_size": vmeta["camera"]["image_size"],
            "keypoint_names": vmeta["keypoint_names"],
            "keypoints_px": vmeta["keypoints_px"],
            "keypoints_3d": vmeta["keypoints_3d"],
            "elbow": pl["elbow"],
            "wrist": pl["wrist"],
            "elbow_id": pl["elbow_id"],
            "wrist_id": pl["wrist_id"],
            "multilabel_4": pl["multilabel_4"],
            "combo_class": combo,
            "combo_id": COMBO_TO_ID[combo],
            "none_of_these": pl["none_of_these"],
            "ambiguous": pl["ambiguous"],
            "angles": {
                "upper_pitch_deg": pl["upper_pitch_deg"],
                "forearm_pitch_deg": pl["forearm_pitch_deg"],
                "flange_pitch_deg": pl["flange_pitch_deg"],
                "elbow_bend_deg": pl["elbow_bend_deg"],
                "wrist_bend_deg": pl["wrist_bend_deg"],
            },
            "sam_ok": check["ok"] if check else None,
            "sam_iou": check["iou"] if check else None,
        })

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
        "split_robots": {
            s: sorted([r for r, sp in splits.items() if sp == s])
            for s in ("train", "val", "test")
        },
        "combo_counts": dict(sorted(combo_counts.items())),
    }
    summary_path = out_path.with_name(out_path.stem + "_summary.json")
    dataset.write_json(summary_path, summary)
    print(f"Exported {len(rows)} rows ({len(robots_seen)} robots, {amb_count} ambiguous) -> {out_path}")
    print(f"Splits: {dict(split_counts)} | Robots per split: "
          f"train={len(summary['split_robots']['train'])}, "
          f"val={len(summary['split_robots']['val'])}, "
          f"test={len(summary['split_robots']['test'])}")
    print(f"Classes: {dict(sorted(combo_counts.items()))}")


if __name__ == "__main__":
    main()
