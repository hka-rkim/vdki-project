"""Teil 2 - Daten laden und Klassifikator trainieren/bewerten/speichern.

Datenablage:  data/trajectories/<klasse>/<clip>.csv   (erzeugt mit scripts/extract_trajectories.py)
Ergebnisse:   experiments/runs_motion/<zeit>_<name>/   (Kennzahlen, Konfusionsmatrix, Modell-Bundle)
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np

from robotpose.config import EXPERIMENTS_DIR, MOTION_CLASSES, TRAJECTORY_DIR
from robotpose.motion import classifiers as clf
from robotpose.motion.features import FEATURE_NAMES, trajectory_to_vector
from robotpose.motion.tracking import load_trajectory_csv
from robotpose.training.evaluate import metrics_from_confusion, plot_confusion_matrix, classification_report_text
from robotpose.training.experiment import write_json

MOTION_RUNS_DIR = EXPERIMENTS_DIR / "runs_motion"

MODEL_FACTORIES: dict[str, Callable[..., clf.BaseClassifier]] = {
    "knn": clf.KNN,
    "naive_bayes": clf.GaussianNaiveBayes,
    "decision_tree": clf.DecisionTree,
    "perceptron": clf.Perceptron,
    "mlp": clf.MLP,
}


def load_trajectory_dataset(root: str | Path = TRAJECTORY_DIR, classes: list[str] = MOTION_CLASSES,
                            **feature_kwargs) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Liest alle CSVs -> (X Merkmale, y Labels, Dateinamen)."""
    root = Path(root)
    X, y, names = [], [], []
    for idx, cls in enumerate(classes):
        for p in sorted((root / cls).glob("*.csv")):
            pts, fps, _ = load_trajectory_csv(p)
            X.append(trajectory_to_vector(pts, fps, **feature_kwargs))
            y.append(idx)
            names.append(p.name)
    if not X:
        raise FileNotFoundError(f"Keine Bahn-CSVs unter {root}/<klasse>/ gefunden.")
    return np.vstack(X), np.asarray(y), names


def train_motion_model(X: np.ndarray, y: np.ndarray, model_name: str = "knn", params: dict | None = None,
                       classes: list[str] = MOTION_CLASSES, scale: bool = True, cv_folds: int = 5,
                       run_name: str | None = None, runs_dir: Path = MOTION_RUNS_DIR, notes: str = "") -> dict:
    """Kreuzvalidiert, trainiert dann auf allen Daten und speichert Bundle + Kennzahlen."""
    params = params or {}
    if model_name not in MODEL_FACTORIES:
        raise ValueError(f"model_name muss eines von {list(MODEL_FACTORIES)} sein")
    factory = lambda: MODEL_FACTORIES[model_name](**params)  # noqa: E731

    cv = clf.cross_validate(factory, X, y, k=min(cv_folds, int(np.bincount(y).min())), scale=scale)
    scaler = clf.StandardScaler().fit(X) if scale else None
    Xs = scaler.transform(X) if scaler else X
    model = factory()
    if isinstance(model, clf.DecisionTree):
        model.fit(Xs, y, feature_names=FEATURE_NAMES)
    else:
        model.fit(Xs, y)
    bundle = clf.MotionModelBundle(model, scaler, FEATURE_NAMES, classes,
                                   meta={"model_name": model_name, "params": params, "cv": cv})

    run_dir = runs_dir / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}_{run_name or model_name}"
    run_dir.mkdir(parents=True, exist_ok=True)
    bundle.save(run_dir / "motion_model.pkl")
    metrics = metrics_from_confusion(cv["confusion"], classes)
    metrics.update({"model": model_name, "params": params, "cv_folds": len(cv["fold_accuracies"]),
                    "cv_mean_accuracy": cv["mean_accuracy"], "cv_std_accuracy": cv["std_accuracy"],
                    "n_samples": int(len(y)), "per_class_counts": np.bincount(y, minlength=len(classes)).tolist(),
                    "notes": notes, "run_dir": str(run_dir)})
    write_json(metrics, run_dir / "metrics.json")
    plot_confusion_matrix(cv["confusion"], classes, run_dir / "confusion_matrix_cv.png",
                          f"Konfusionsmatrix Kreuzvalidierung ({model_name})")
    (run_dir / "report.txt").write_text(classification_report_text(metrics), encoding="utf-8")
    if isinstance(model, clf.DecisionTree):
        (run_dir / "baum_regeln.txt").write_text(model.print_rules(classes), encoding="utf-8")
    if hasattr(model, "loss_history_") or hasattr(model, "errors_per_epoch_"):
        _plot_convergence(model, run_dir / "konvergenz.png")

    _append_motion_summary(runs_dir, run_dir.name, model_name, params, metrics, notes)
    return metrics


def _plot_convergence(model, path: Path) -> None:
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.5))
    if hasattr(model, "loss_history_"):
        ax.plot(model.loss_history_)
        ax.set_ylabel("Kreuzentropie-Loss")
    else:
        ax.plot(model.errors_per_epoch_)
        ax.set_ylabel("Fehlklassifikationen je Epoche")
    ax.set_xlabel("Epoche")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _append_motion_summary(runs_dir: Path, run_id: str, model_name: str, params: dict, metrics: dict, notes: str) -> None:
    import csv
    from robotpose.training.experiment import summary_path
    path = summary_path(run_id, runs_dir)
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["run_id", "model", "params", "n_samples", "cv_folds", "cv_mean_acc", "cv_std_acc", "macro_f1", "notes"])
        w.writerow([run_id, model_name, json.dumps(params), metrics["n_samples"], metrics["cv_folds"],
                    round(metrics["cv_mean_accuracy"], 4), round(metrics["cv_std_accuracy"], 4),
                    round(metrics["macro_f1"], 4), notes])
