"""Schritt 1.3 - ROI-Labeling-Werkzeug: Bilder aus data/raw durchgehen, Roboter einrahmen, Klasse per Taste.

    python scripts/roi_tool.py                         # alle Bilder in data/raw
    python scripts/roi_tool.py --src data/raw/web_batch2 --skip-done
    python scripts/roi_tool.py --propose               # Vorschläge per Hintergrundsubtraktion (einfarbiger Hintergrund)

Tasten: Rechteck ziehen + ENTER | 1-5 Klasse | 0 verwerfen | n nächstes Bild | u undo | q Ende
Ausgabe: data/roi/<klasse>/<quelle>__<n>.jpg + data/manifests/roi_manifest.csv (wer, wann, welche Box)
"""
import _bootstrap  # noqa: F401
import argparse
import csv
from pathlib import Path

from robotpose.config import MANIFEST_DIR, POSE_CLASSES, RAW_DIR, ROI_DIR
from robotpose.data.preprocess import list_images
from robotpose.data.roi import ManualRoiLabeler, boxes_from_background_subtraction


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=str(RAW_DIR))
    ap.add_argument("--out", default=str(ROI_DIR))
    ap.add_argument("--manifest", default=str(MANIFEST_DIR / "roi_manifest.csv"))
    ap.add_argument("--skip-done", action="store_true", help="Bilder überspringen, die schon im Manifest stehen")
    ap.add_argument("--propose", action="store_true", help="ROI-Vorschläge per Hintergrundsubtraktion")
    ap.add_argument("--margin", type=float, default=1.05, help="Rand um die Box (1.05 = 5 %%)")
    args = ap.parse_args()

    images = list_images(args.src)
    if args.skip_done and Path(args.manifest).exists():
        with open(args.manifest, newline="", encoding="utf-8") as f:
            done = {row["source_path"] for row in csv.DictReader(f)}
        images = [p for p in images if p.as_posix() not in done]
    if not images:
        raise SystemExit(f"Keine (neuen) Bilder unter {args.src}")
    print(f"{len(images)} Bilder. Klassen: {POSE_CLASSES}")
    tool = ManualRoiLabeler(POSE_CLASSES, args.out, args.manifest, margin=args.margin,
                            propose_boxes=boxes_from_background_subtraction if args.propose else None)
    n = tool.run(images)
    print(f"{n} Zuschnitte gespeichert. Manifest: {args.manifest}")


if __name__ == "__main__":
    main()
