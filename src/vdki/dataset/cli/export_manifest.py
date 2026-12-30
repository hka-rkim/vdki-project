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
from vdki.dataset.labels import ALL_CLASS_COMBOS
from vdki.dataset.splits import assign_robot_splits, robot_maker

COMBO_TO_ID = {f"{e}_{w}": i for i, (e, w) in enumerate(ALL_CLASS_COMBOS)}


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
        pmeta = dataset.read_json(pf["meta"]) if pf["meta"].exists() else {}
        check = dataset.read_json(pf["check"]) if pf["check"].exists() else None
        if args.only_sam_ok and not (check and check.get("ok")):
            continue
        pl = relabel(vmeta)
        if args.drop_ambiguous and pl.get("ambiguous"):
            continue
        robots_seen.add(vmeta["robot"])
        entries.append((sid, vf, pf, vmeta, pmeta, check, pl))

    if args.max_per_robot_class:
        groups = [(vmeta["robot"], f"{pl['elbow']}_{pl['wrist']}") for _, _, _, vmeta, _, _, pl in entries]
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
    for sid, vf, pf, vmeta, pmeta, check, pl in entries:
        combo = f"{pl['elbow']}_{pl['wrist']}"
        split = splits[vmeta["robot"]]
        split_counts[split] += 1
        combo_counts[combo] += 1
        amb_count += int(bool(pl.get("ambiguous")))
        rows.append(
            {
                "id": sid,
                "split": split,
                "source": pmeta.get("mode", "flux_a4"),
                "image_path": str(pf["image"].relative_to(dataset.PROJECT_ROOT)),
                "viewport_rgb_path": str(vf["rgb"].relative_to(dataset.PROJECT_ROOT)),
                "mask_path": str(vf["mask"].relative_to(dataset.PROJECT_ROOT)),
                "mount_mask_path": str(vf["mount_mask"].relative_to(dataset.PROJECT_ROOT))
                if vf["mount_mask"].exists()
                else None,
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
                    "elbow_bisector_pitch_deg": pl["elbow_bisector_pitch_deg"],
                    "wrist_bisector_pitch_deg": pl["wrist_bisector_pitch_deg"],
                },
                "sam_ok": check["ok"] if check else None,
                "sam_iou": check["iou"] if check else None,
            }
        )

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
