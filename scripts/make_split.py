"""Train/Val/Test-Aufteilung erzeugen (gruppiert nach Quellbild, stratifiziert nach Klasse).

    python scripts/make_split.py --name v1
    python scripts/make_split.py --name v2_gray --processed data/processed_gray --ratios 0.7 0.15 0.15

Ausgabe: data/splits/<name>/{train,val,test}.csv + summary.json (Tabelle für die Ausarbeitung wird gedruckt).
"""
import _bootstrap  # noqa: F401
import argparse
import shutil
from pathlib import Path

from robotpose.config import POSE_CLASSES, PROCESSED_DIR, RANDOM_SEED, SPLITS_DIR
from robotpose.data.split import collect_items, format_summary, grouped_stratified_split, write_split


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="v1", help="Name des Splits (Ordner unter data/splits)")
    ap.add_argument("--processed", default=str(PROCESSED_DIR))
    ap.add_argument("--ratios", type=float, nargs=3, default=(0.7, 0.15, 0.15), metavar=("TRAIN", "VAL", "TEST"))
    ap.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = ap.parse_args()

    items = collect_items(args.processed, POSE_CLASSES)
    if not items:
        raise SystemExit(f"Keine Bilder unter {args.processed}/<klasse>/ - erst scripts/preprocess.py ausführen.")
    split = grouped_stratified_split(items, tuple(args.ratios), args.seed)
    out_dir = SPLITS_DIR / args.name
    summary = write_split(split, out_dir, POSE_CLASSES)
    pp = Path(args.processed) / "preprocess_config.json"
    if pp.exists():
        shutil.copy(pp, out_dir / "preprocess_config.json")
    print(f"Split '{args.name}' geschrieben nach {out_dir}\n")
    print(format_summary(summary))
    print("\nDiese Tabelle gehört in die Ausarbeitung (Abschnitt 'Dateneigenschaften').")


if __name__ == "__main__":
    main()
