"""Step 3: check that every photo of a run still matches its viewport.

    uv run --extra data-generation scripts/check_photos.py --run pilot02

Writes data/photos/<run>/<id>_check.json ({"recall", "precision", "iou", "centroid_shift", "background_flat",
"ok"}) and prints a summary. Besides alignment it rejects photos whose background is still the plain viewport.
Only photos with "ok": true should go into training -- the others have keypoint labels that no longer fit.
"""

import argparse

import numpy as np
from PIL import Image

from vdki import dataset
from vdki.data_generation.image_generation.quality import AlignmentChecker, background_flatness, compare


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="viewport run")
    p.add_argument("--photos", help="photo folder name under data/photos (default: same as --run)")
    p.add_argument("--min-recall", type=float, default=0.95)
    p.add_argument("--min-precision", type=float, default=0.9)
    p.add_argument("--max-flat", type=float, default=0.85, help="max. share of texture-less background")
    p.add_argument("--reuse-masks", action="store_true", help="use saved <id>_sam.png instead of running SAM")
    p.add_argument("--device", help="cuda or cpu (default: cuda if available)")
    p.add_argument("--save-masks", action="store_true", help="also write the SAM mask as <id>_sam.png")
    args = p.parse_args()
    args.photos = args.photos or args.run

    checker = None if args.reuse_masks else AlignmentChecker(args.device)
    n = n_ok = 0
    for sid in dataset.list_ids(dataset.viewport_dir(args.run)):
        vf, pf = dataset.viewport_files(args.run, sid), dataset.photo_files(args.photos, sid)
        if not pf["image"].exists():
            continue
        mask = np.array(Image.open(vf["mask"])) > 0
        mount = np.array(Image.open(vf["mount_mask"])) > 0 if vf["mount_mask"].exists() else None
        sam_file = pf["image"].with_name(f"{sid}_sam.png")
        if checker is None:
            sam = np.array(Image.open(sam_file)) > 0
            a = compare(mask, sam, mount)
        else:
            a, sam = checker.check(Image.open(pf["image"]), mask, mount, seed=int(sid))
            if args.save_masks:
                Image.fromarray(sam.astype(np.uint8) * 255).save(sam_file)
        photo = Image.open(pf["image"])
        flat = background_flatness(photo, mask | mount if mount is not None else mask)
        aligned = a.ok(args.min_recall, args.min_precision)
        ok = aligned and flat <= args.max_flat
        dataset.write_json(
            pf["check"],
            {
                "recall": round(a.recall, 4),
                "precision": round(a.precision, 4),
                "iou": round(a.iou, 4),
                "centroid_shift": round(a.centroid_shift, 1),
                "background_flat": round(flat, 3),
                "aligned": aligned,
                "min_recall": args.min_recall,
                "min_precision": args.min_precision,
                "max_flat": args.max_flat,
                "ok": ok,
            },
        )
        n, n_ok = n + 1, n_ok + ok
        print(
            f"{sid}  recall {a.recall:.2f}  precision {a.precision:.2f}  IoU {a.iou:.2f}  "
            f"shift {a.centroid_shift:5.1f}px  flat {flat:.2f}  {'ok' if ok else 'REJECT'}",
            flush=True,
        )
    print(
        f"{n_ok}/{n} photos ok (recall >= {args.min_recall}, precision >= {args.min_precision}, "
        f"background flat <= {args.max_flat})"
    )


if __name__ == "__main__":
    main()
