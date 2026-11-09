"""Experiment-Protokoll: jeder Trainingslauf bekommt einen eigenen Ordner und eine Zeile in summary.csv.

Die Aufgabe verlangt: "Alle Konvergenz- und Lossfunktionen inkl. Validierung sowie Accuracy für jeden
geänderten Parameter protokollieren (wenn es besser wird, ebenso wie wenn es schlechter wird)".
Genau das passiert hier automatisch - niemand muss Zahlen von Hand abschreiben.

Ordner:  experiments/runs/<JJJJMMTT-HHMMSS>_<name>/
    config.yaml                    vollständige Konfiguration des Laufs (reproduzierbar!)
    history.csv                    Loss/Accuracy je Epoche (Training + Validierung)
    curves.png                     Lernkurven
    confusion_matrix_*.png         Konfusionsmatrizen (val + test, roh + normiert)
    classification_report_*.txt    Precision/Recall/F1 je Klasse
    metrics.json                   alle Kennzahlen (auch für die Tabelle in der Ausarbeitung)
    model.keras                    gespeichertes Modell (nicht in Git -> Cloud/ZIP)
    preprocess.json                Vorverarbeitungs-Parameter, die zu diesem Modell gehören
Tabelle: experiments/runs/summary.csv  (eine Zeile pro Lauf -> direkt in die Ausarbeitung übernehmen)
"""
from __future__ import annotations

import csv
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from robotpose.config import RUNS_DIR

SUMMARY_FIELDS = [
    "run_id", "name", "model_type", "base_model", "split", "image_size", "grayscale", "augmentation",
    "conv_blocks", "dense_units", "kernel_size", "activation", "batch_norm", "dropout",
    "optimizer", "learning_rate", "batch_size", "loss", "epochs_max", "epochs_trained", "best_epoch",
    "early_stopping", "fine_tuning", "params_total",
    "train_acc_at_best", "val_loss_best", "val_acc", "val_macro_f1", "test_acc", "test_macro_f1",
    "train_time_s", "notes",
]


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    cfg.setdefault("name", Path(path).stem)
    return cfg


def save_config(cfg: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)


def deep_update(base: dict, override: dict) -> dict:
    """Verschachtelte Dicts zusammenführen (für Hyperparameter-Varianten einer Basis-Konfiguration)."""
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def set_by_dotted_key(cfg: dict, dotted: str, value: Any) -> dict:
    """'training.learning_rate' = 0.01  ->  cfg['training']['learning_rate'] = 0.01"""
    out = json.loads(json.dumps(cfg))  # tiefe Kopie
    node = out
    keys = dotted.split(".")
    for k in keys[:-1]:
        node = node.setdefault(k, {})
    node[keys[-1]] = value
    return out


def slugify(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "-", name).strip("-") or "run"


def new_run_dir(name: str, runs_dir: Path = RUNS_DIR) -> Path:
    run_id = f"{datetime.now().strftime('%Y%m%d-%H%M%S')}_{slugify(name)}"
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def write_json(obj: Any, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=_json_default)


def _json_default(o: Any):
    try:
        import numpy as np
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:  # pragma: no cover
        pass
    if isinstance(o, Path):
        return str(o)
    return str(o)


def summary_path(run_id: str, runs_dir: Path = RUNS_DIR) -> Path:
    """Übungsläufe mit synthetischen Daten landen in summary_synthetic.csv (nicht in Git), echte in summary.csv."""
    return runs_dir / ("summary_synthetic.csv" if "synthetic" in run_id.lower() else "summary.csv")


def append_summary(row: dict, runs_dir: Path = RUNS_DIR) -> Path:
    path = summary_path(str(row.get("run_id", "")), runs_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in SUMMARY_FIELDS})
    return path


def summary_row(cfg: dict, run_dir: Path, metrics: dict) -> dict:
    """Baut die Zeile für summary.csv aus Konfiguration + Ergebnis."""
    model_type = cfg.get("model", {}).get("type", "cnn")
    mcfg = cfg.get("model", {}).get(model_type, {})
    tcfg = cfg.get("training", {})
    ft = cfg.get("fine_tuning", {})
    es = tcfg.get("early_stopping", {})
    fmt = lambda v: json.dumps(v) if isinstance(v, (list, dict)) else v  # noqa: E731
    return {
        "run_id": run_dir.name,
        "name": cfg.get("name", ""),
        "model_type": model_type,
        "base_model": mcfg.get("base_model", "") if model_type == "transfer" else "",
        "split": cfg.get("data", {}).get("split", ""),
        "image_size": fmt(metrics.get("input_shape", "")),
        "grayscale": cfg.get("data", {}).get("grayscale", False),
        "augmentation": mcfg.get("augmentation", ""),
        "conv_blocks": fmt(mcfg.get("conv_blocks", "")),
        "dense_units": fmt(mcfg.get("dense_units", "")),
        "kernel_size": mcfg.get("kernel_size", ""),
        "activation": mcfg.get("activation", ""),
        "batch_norm": mcfg.get("batch_norm", ""),
        "dropout": mcfg.get("dropout_dense", mcfg.get("dropout", "")),
        "optimizer": tcfg.get("optimizer", ""),
        "learning_rate": tcfg.get("learning_rate", ""),
        "batch_size": tcfg.get("batch_size", ""),
        "loss": tcfg.get("loss", ""),
        "epochs_max": tcfg.get("epochs", ""),
        "epochs_trained": metrics.get("history_info", {}).get("epochs_trained", ""),
        "best_epoch": metrics.get("history_info", {}).get("best_epoch", ""),
        "early_stopping": f"{es.get('monitor', 'val_loss')}/p{es.get('patience', '')}" if es.get("enabled", True) else "aus",
        "fine_tuning": f"{ft.get('unfreeze_layers')}L/{ft.get('epochs')}ep/lr{ft.get('learning_rate')}" if ft.get("enabled") else "",
        "params_total": metrics.get("params", {}).get("total", ""),
        "train_acc_at_best": _r(metrics.get("history_info", {}).get("accuracy_at_best")),
        "val_loss_best": _r(metrics.get("history_info", {}).get("best_val_loss")),
        "val_acc": _r(metrics.get("val", {}).get("accuracy")),
        "val_macro_f1": _r(metrics.get("val", {}).get("macro_f1")),
        "test_acc": _r(metrics.get("test", {}).get("accuracy")),
        "test_macro_f1": _r(metrics.get("test", {}).get("macro_f1")),
        "train_time_s": _r(metrics.get("train_time_s"), 1),
        "notes": cfg.get("notes", ""),
    }


def _r(v, nd: int = 4):
    return "" if v is None else round(float(v), nd)


def load_summary(runs_dir: Path = RUNS_DIR, include_synthetic: bool = True):
    """summary.csv (+ summary_synthetic.csv) als pandas.DataFrame (für Vergleichstabellen/-plots in Notebooks)."""
    import pandas as pd
    names = ["summary.csv"] + (["summary_synthetic.csv"] if include_synthetic else [])
    frames = [pd.read_csv(runs_dir / n) for n in names if (runs_dir / n).exists()]
    if not frames:
        return pd.DataFrame(columns=SUMMARY_FIELDS)
    return pd.concat(frames, ignore_index=True)
