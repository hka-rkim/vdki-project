"""Schritt 2.3 - Bewegungsklassifikator (EIGENES Verfahren) trainieren, kreuzvalidieren, speichern.

    python scripts/train_motion.py --compare                         # alle Verfahren vergleichen (Kreuzvalidierung)
    python scripts/train_motion.py --model knn --params k=5 weighted=true
    python scripts/train_motion.py --model decision_tree --params max_depth=4
    python scripts/train_motion.py --model mlp --params hidden=[16,8] lr=0.05 epochs=400
    python scripts/train_motion.py --data data/synthetic/trajectories --compare   # mit synthetischen Bahnen üben

Ergebnis: experiments/runs_motion/<zeit>_<name>/ (metrics.json, Konfusionsmatrix, motion_model.pkl) + summary.csv
"""
import _bootstrap  # noqa: F401
import argparse

import yaml

from robotpose.config import MOTION_CLASSES, TRAJECTORY_DIR
from robotpose.motion.classifiers import compare_classifiers
from robotpose.motion.features import FEATURE_NAMES
from robotpose.motion.train import MODEL_FACTORIES, load_trajectory_dataset, train_motion_model


def parse_params(items: list[str]) -> dict:
    out = {}
    for it in items:
        k, v = it.split("=", 1)
        val = yaml.safe_load(v)
        out[k] = tuple(val) if isinstance(val, list) and k == "hidden" else val
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(TRAJECTORY_DIR))
    ap.add_argument("--model", choices=list(MODEL_FACTORIES), default="knn")
    ap.add_argument("--params", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--no-scale", action="store_true", help="Merkmale nicht standardisieren")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--compare", action="store_true", help="Standardkandidaten vergleichen statt ein Modell trainieren")
    ap.add_argument("--name")
    ap.add_argument("--notes", default="")
    args = ap.parse_args()

    X, y, names = load_trajectory_dataset(args.data)
    print(f"{len(y)} Bahnen, {X.shape[1]} Merkmale: {FEATURE_NAMES}")
    import numpy as np
    print("Klassen:", {c: int(n) for c, n in zip(MOTION_CLASSES, np.bincount(y, minlength=len(MOTION_CLASSES)))})

    if args.compare:
        rows = compare_classifiers(X, y, k=args.folds)
        print(f"\n{'Verfahren':<32}{'CV-Genauigkeit':>16}{'± Std':>8}")
        for r in rows:
            print(f"{r['model']:<32}{r['mean_accuracy']:>16.3f}{r['std_accuracy']:>8.3f}")
        print("\nInterpretation: Verfahren mit hoher Genauigkeit UND kleiner Streuung bevorzugen; bei Gleichstand das einfachere.")
        return

    # Übungsläufe auf synthetischen Daten bekommen das Präfix "synthetic_" -> von .gitignore ausgeschlossen
    run_name = args.name or (f"synthetic_{args.model}" if "synthetic" in str(args.data).lower() else None)
    metrics = train_motion_model(X, y, args.model, parse_params(args.params), scale=not args.no_scale,
                                 cv_folds=args.folds, run_name=run_name, notes=args.notes)
    print(f"\n{args.model} {metrics['params']}: CV-Genauigkeit {metrics['cv_mean_accuracy']:.3f} ± {metrics['cv_std_accuracy']:.3f}, "
          f"Macro-F1 {metrics['macro_f1']:.3f}")
    print("Ergebnisse:", metrics["run_dir"])


if __name__ == "__main__":
    main()
