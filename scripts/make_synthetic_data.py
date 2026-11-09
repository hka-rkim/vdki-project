"""Synthetische Testdaten erzeugen und komplett aufbereiten (Bilder -> processed -> Split, Bahnen -> CSV).

    python scripts/make_synthetic_data.py                # 40 Bilder/Klasse, 30 Bahnen/Klasse
    python scripts/make_synthetic_data.py --n-images 80 --n-trajectories 50

Danach kann man sofort trainieren:  python scripts/train.py experiments/configs/synthetic_smoke.yaml
"""
import _bootstrap  # noqa: F401
import argparse
import json

from robotpose.config import POSE_CLASSES, SPLITS_DIR, SYNTHETIC_DIR
from robotpose.data.preprocess import PreprocessConfig, preprocess_folder
from robotpose.data.split import collect_items, format_summary, grouped_stratified_split, write_split
from robotpose.synthetic import make_synthetic_image_dataset, make_synthetic_trajectory_dataset


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-images", type=int, default=40, help="Bilder je Klasse")
    ap.add_argument("--n-trajectories", type=int, default=30, help="Bahnen je Klasse")
    ap.add_argument("--size", type=int, default=96, help="Bildgröße nach Vorverarbeitung (klein = schnell)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    roi_dir, proc_dir = SYNTHETIC_DIR / "roi", SYNTHETIC_DIR / "processed"
    print("Erzeuge synthetische Bilder ->", roi_dir)
    make_synthetic_image_dataset(roi_dir, args.n_images, args.seed)

    cfg = PreprocessConfig(image_size=(args.size, args.size))
    counts = preprocess_folder(roi_dir, proc_dir, cfg, POSE_CLASSES, overwrite=True)
    (proc_dir / "preprocess_config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
    print("Vorverarbeitet:", counts)

    split = grouped_stratified_split(collect_items(proc_dir, POSE_CLASSES), seed=args.seed)
    split_dir = SPLITS_DIR / "synthetic"
    summary = write_split(split, split_dir, POSE_CLASSES)
    (split_dir / "preprocess_config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
    print("Split ->", split_dir)
    print(format_summary(summary))

    traj_dir = SYNTHETIC_DIR / "trajectories"
    print("Erzeuge synthetische Bahnen ->", traj_dir)
    print(make_synthetic_trajectory_dataset(traj_dir, args.n_trajectories, args.seed))
    print("\nFertig. Nächster Schritt:  python scripts/train.py experiments/configs/synthetic_smoke.yaml")


if __name__ == "__main__":
    main()
