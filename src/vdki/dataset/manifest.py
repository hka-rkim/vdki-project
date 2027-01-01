"""Shared JSONL photo manifest entries."""

from .labels import ALL_CLASS_COMBOS
from .models import Metadata, PoseLabels
from .splits import robot_maker
from .storage import PROJECT_ROOT, photo_files, read_json, viewport_files

COMBO_TO_ID = {f"{e}_{w}": i for i, (e, w) in enumerate(ALL_CLASS_COMBOS)}


def photo_row(
    run: str, photos: str, sid: str, split: str, vmeta: Metadata, pl: PoseLabels, check: Metadata | None
) -> dict[str, object]:
    vf = viewport_files(run, sid)
    pf = photo_files(photos, sid)
    pmeta: Metadata = read_json(pf["meta"]) if pf["meta"].exists() else {}
    combo = f"{pl['elbow']}_{pl['wrist']}"
    return {
        "id": sid,
        "split": split,
        "source": pmeta.get("mode", "flux_a4"),
        "image_path": str(pf["image"].relative_to(PROJECT_ROOT)),
        "viewport_rgb_path": str(vf["rgb"].relative_to(PROJECT_ROOT)),
        "mask_path": str(vf["mask"].relative_to(PROJECT_ROOT)),
        "mount_mask_path": str(vf["mount_mask"].relative_to(PROJECT_ROOT)) if vf["mount_mask"].exists() else None,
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
