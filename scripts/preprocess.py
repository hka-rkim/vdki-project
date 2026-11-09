"""Schritt 1.4 - ROI-Zuschnitte vorverarbeiten (data/roi -> data/processed) und die Parameter protokollieren.

    python scripts/preprocess.py                                  # Standard: 128x128, Farbe
    python scripts/preprocess.py --size 160 --grayscale --clahe   # Varianten für Experimente
    python scripts/preprocess.py --dst data/processed_gray --grayscale

Die verwendeten Parameter landen in <dst>/preprocess_config.json und wandern später mit dem Modell mit.
"""
import _bootstrap  # noqa: F401
import argparse
import json

from robotpose.config import POSE_CLASSES, PROCESSED_DIR, ROI_DIR
from robotpose.data.preprocess import PreprocessConfig, preprocess_folder


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=str(ROI_DIR))
    ap.add_argument("--dst", default=str(PROCESSED_DIR))
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--grayscale", action="store_true")
    ap.add_argument("--clahe", action="store_true")
    ap.add_argument("--blur", type=int, default=0, help="Gauß-Kernel (0=aus, sonst 3/5/7)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    cfg = PreprocessConfig(image_size=(args.size, args.size), grayscale=args.grayscale, clahe=args.clahe,
                           blur_kernel=args.blur)
    counts = preprocess_folder(args.src, args.dst, cfg, POSE_CLASSES, overwrite=args.overwrite)
    from pathlib import Path
    Path(args.dst).mkdir(parents=True, exist_ok=True)
    (Path(args.dst) / "preprocess_config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
    print("Vorverarbeitung:", cfg)
    for cls, n in counts.items():
        print(f"  {cls:<20} {n:5d} Bilder")
    print(f"  {'gesamt':<20} {sum(counts.values()):5d}")
    if min(counts.values()) == 0:
        print("WARNUNG: Mindestens eine Klasse hat 0 Bilder - Ordnernamen in data/roi prüfen:", POSE_CLASSES)


if __name__ == "__main__":
    main()
