"""Trainingsroutine für eigenes CNN und Transfer Learning - gesteuert durch EINE YAML-Konfiguration.

Beispiel (experiments/configs/cnn_baseline.yaml):

    name: cnn_baseline
    seed: 42
    data:
      split: v1              # data/splits/v1/{train,val,test}.csv
      grayscale: false
    model:
      type: cnn              # cnn | transfer
      cnn:                   # Felder von models.cnn.CNNConfig (input_shape/n_classes werden automatisch gesetzt)
        conv_blocks: [32, 64, 128]
        kernel_size: 3
        activation: relu
        dense_units: [128]
        dropout_dense: 0.3
        augmentation: light
      transfer:              # Felder von models.transfer.TransferConfig (nur bei type: transfer)
        base_model: MobileNetV2
    training:
      epochs: 30
      batch_size: 32
      optimizer: adam        # adam | adamw | sgd | rmsprop | nadam
      optimizer_kwargs: {}   # z. B. {momentum: 0.9} bei sgd
      learning_rate: 0.001
      loss: sparse_categorical_crossentropy   # | categorical_crossentropy | focal
      label_smoothing: 0.0
      class_weights: false
      early_stopping: {enabled: true, monitor: val_loss, patience: 6, restore_best_weights: true}
      reduce_lr: {enabled: false, factor: 0.5, patience: 3, min_lr: 1.0e-6}
    fine_tuning:             # nur transfer
      enabled: false
      unfreeze_layers: 30
      epochs: 10
      learning_rate: 1.0e-5
    notes: "Was wurde gegenüber dem letzten Lauf geändert und warum?"

Aufruf:  python scripts/train.py experiments/configs/cnn_baseline.yaml
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np

try:
    import keras
except ImportError:  # pragma: no cover
    from tensorflow import keras  # type: ignore

from robotpose.config import POSE_CLASSES, PROCESSED_DIR, RUNS_DIR, SPLITS_DIR
from robotpose.data.dataset import class_weights_from_labels, load_split_arrays
from robotpose.models.cnn import CNNConfig, build_cnn, count_params
from robotpose.models.transfer import TransferConfig, build_transfer_model, unfreeze_top_layers
from robotpose.training import evaluate as ev
from robotpose.training.experiment import append_summary, new_run_dir, save_config, summary_row, write_json

OPTIMIZERS = {
    "adam": keras.optimizers.Adam,
    "adamw": keras.optimizers.AdamW,
    "sgd": keras.optimizers.SGD,
    "rmsprop": keras.optimizers.RMSprop,
    "nadam": keras.optimizers.Nadam,
    "adagrad": keras.optimizers.Adagrad,
}


def make_optimizer(name: str, learning_rate: float, **kwargs):
    name = name.lower()
    if name not in OPTIMIZERS:
        raise ValueError(f"Unbekannter Optimierer '{name}'. Erlaubt: {list(OPTIMIZERS)}")
    return OPTIMIZERS[name](learning_rate=learning_rate, **kwargs)


def make_loss(name: str, label_smoothing: float = 0.0):
    """Gibt (Loss-Objekt, one_hot_noetig) zurück."""
    name = name.lower()
    if name in ("sparse_categorical_crossentropy", "sparse") and label_smoothing == 0:
        return keras.losses.SparseCategoricalCrossentropy(), False
    if name in ("categorical_crossentropy", "sparse_categorical_crossentropy", "sparse", "categorical"):
        return keras.losses.CategoricalCrossentropy(label_smoothing=label_smoothing), True
    if name == "focal":
        return keras.losses.CategoricalFocalCrossentropy(label_smoothing=label_smoothing), True
    raise ValueError(f"Unbekannte Lossfunktion '{name}'")


def _labels_for_loss(y: np.ndarray, one_hot: bool, n_classes: int) -> np.ndarray:
    return keras.utils.to_categorical(y, n_classes) if one_hot else y


def build_model_from_config(cfg: dict, input_shape: tuple[int, int, int], n_classes: int):
    """Rückgabe (modell, basis_oder_None)."""
    mcfg = cfg.get("model", {})
    mtype = mcfg.get("type", "cnn")
    if mtype == "cnn":
        c = CNNConfig.from_dict({**mcfg.get("cnn", {}), "input_shape": input_shape, "n_classes": n_classes,
                                 "seed": cfg.get("seed", 42)})
        return build_cnn(c), None
    if mtype == "transfer":
        c = TransferConfig.from_dict({**mcfg.get("transfer", {}), "input_shape": input_shape, "n_classes": n_classes,
                                      "seed": cfg.get("seed", 42)})
        return build_transfer_model(c)
    raise ValueError(f"model.type muss 'cnn' oder 'transfer' sein, nicht '{mtype}'")


def _callbacks(tcfg: dict, run_dir: Path) -> list:
    cbs: list = [keras.callbacks.CSVLogger(str(run_dir / "history_raw.csv"), append=True)]
    es = tcfg.get("early_stopping", {"enabled": True})
    if es.get("enabled", True):
        cbs.append(keras.callbacks.EarlyStopping(
            monitor=es.get("monitor", "val_loss"), patience=int(es.get("patience", 6)),
            restore_best_weights=bool(es.get("restore_best_weights", True)), verbose=1))
    rl = tcfg.get("reduce_lr", {"enabled": False})
    if rl.get("enabled", False):
        cbs.append(keras.callbacks.ReduceLROnPlateau(
            monitor=rl.get("monitor", "val_loss"), factor=float(rl.get("factor", 0.5)),
            patience=int(rl.get("patience", 3)), min_lr=float(rl.get("min_lr", 1e-6)), verbose=1))
    return cbs


def _merge_histories(h1: dict, h2: dict | None) -> dict:
    if not h2:
        return {k: [float(v) for v in vals] for k, vals in h1.items()}
    out = {}
    for k in set(h1) | set(h2):
        out[k] = [float(v) for v in h1.get(k, [])] + [float(v) for v in h2.get(k, [])]
    return out


def run_training(cfg: dict, runs_dir: Path = RUNS_DIR, classes: list[str] = POSE_CLASSES,
                 splits_dir: Path = SPLITS_DIR, verbose: int = 1) -> dict:
    """Führt einen kompletten Lauf aus (Training, Auswertung, Speichern). Rückgabe: metrics-Dict inkl. run_dir."""
    seed = int(cfg.get("seed", 42))
    keras.utils.set_random_seed(seed)

    dcfg = cfg.get("data", {})
    tcfg = cfg.get("training", {})
    split_dir = Path(splits_dir) / dcfg.get("split", "v1")
    grayscale = bool(dcfg.get("grayscale", False))

    # 1) Daten
    x_train, y_train = load_split_arrays(split_dir / "train.csv", grayscale)
    x_val, y_val = load_split_arrays(split_dir / "val.csv", grayscale)
    test_csv = split_dir / "test.csv"
    x_test, y_test = load_split_arrays(test_csv, grayscale) if test_csv.exists() else (None, None)
    input_shape = tuple(int(v) for v in x_train.shape[1:])
    n_classes = len(classes)

    run_dir = new_run_dir(cfg.get("name", "run"), runs_dir)
    cfg = dict(cfg)
    cfg["resolved"] = {"input_shape": list(input_shape), "n_train": int(len(y_train)), "n_val": int(len(y_val)),
                       "n_test": int(0 if y_test is None else len(y_test)), "classes": classes}
    save_config(cfg, run_dir / "config.yaml")
    # Vorverarbeitungs-Parameter gehören zum Modell (Live-System muss sie identisch anwenden)
    for pp in (split_dir / "preprocess_config.json", PROCESSED_DIR / "preprocess_config.json"):
        if pp.exists():
            shutil.copy(pp, run_dir / "preprocess.json")
            break

    # 2) Modell
    model, base = build_model_from_config(cfg, input_shape, n_classes)
    loss, one_hot = make_loss(tcfg.get("loss", "sparse_categorical_crossentropy"), float(tcfg.get("label_smoothing", 0.0)))
    optimizer = make_optimizer(tcfg.get("optimizer", "adam"), float(tcfg.get("learning_rate", 1e-3)),
                               **(tcfg.get("optimizer_kwargs") or {}))
    model.compile(optimizer=optimizer, loss=loss, metrics=["accuracy"])
    with open(run_dir / "model_summary.txt", "w", encoding="utf-8") as f:
        model.summary(print_fn=lambda s, **kw: f.write(s + "\n"))
    if verbose:
        model.summary()

    yt, yv = _labels_for_loss(y_train, one_hot, n_classes), _labels_for_loss(y_val, one_hot, n_classes)
    class_weight = class_weights_from_labels(y_train, n_classes) if tcfg.get("class_weights") else None

    # 3) Training Phase 1
    t0 = time.time()
    hist1 = model.fit(x_train, yt, validation_data=(x_val, yv), epochs=int(tcfg.get("epochs", 30)),
                      batch_size=int(tcfg.get("batch_size", 32)), callbacks=_callbacks(tcfg, run_dir),
                      class_weight=class_weight, verbose=verbose)
    history = _merge_histories(hist1.history, None)
    phase_boundary = None

    # 4) optional: Fine-Tuning (nur Transfer Learning)
    ft = cfg.get("fine_tuning", {})
    if base is not None and ft.get("enabled", False):
        phase_boundary = len(history["loss"])
        n_unfrozen = unfreeze_top_layers(base, int(ft.get("unfreeze_layers", 30)))
        model.compile(optimizer=make_optimizer(tcfg.get("optimizer", "adam"), float(ft.get("learning_rate", 1e-5))),
                      loss=loss, metrics=["accuracy"])
        if verbose:
            print(f"Fine-Tuning: {n_unfrozen} Schichten aufgetaut, lr={ft.get('learning_rate', 1e-5)}")
        hist2 = model.fit(x_train, yt, validation_data=(x_val, yv), epochs=int(ft.get("epochs", 10)),
                          batch_size=int(tcfg.get("batch_size", 32)), callbacks=_callbacks(tcfg, run_dir),
                          class_weight=class_weight, verbose=verbose)
        history = _merge_histories(history, hist2.history)
    train_time = time.time() - t0

    # 5) Auswertung + Speichern
    import pandas as pd
    pd.DataFrame(history).rename_axis("epoch").to_csv(run_dir / "history.csv")
    ev.plot_history(history, run_dir / "curves.png", title=cfg.get("name", ""), phase_boundary=phase_boundary)

    metrics: dict = {
        "run_dir": str(run_dir), "name": cfg.get("name"), "input_shape": list(input_shape),
        "params": count_params(model), "train_time_s": train_time,
        "history_info": ev.best_epoch_info(history, tcfg.get("early_stopping", {}).get("monitor", "val_loss")),
        "val": ev.evaluate_split(model, x_val, y_val, classes, run_dir, "val"),
    }
    _, pred_val = ev.predict_classes(model, x_val)
    ev.plot_misclassified(x_val, y_val, pred_val, classes, run_dir / "fehlklassifikationen_val.png")
    if x_test is not None:
        metrics["test"] = ev.evaluate_split(model, x_test, y_test, classes, run_dir, "test")

    model.save(run_dir / "model.keras")
    write_json(metrics, run_dir / "metrics.json")
    write_json({"classes": classes, "input_shape": list(input_shape), "grayscale": grayscale},
               run_dir / "labels.json")
    append_summary(summary_row(cfg, run_dir, metrics), runs_dir)

    if verbose:
        print(f"\n=== {cfg.get('name')} ===")
        print(ev.classification_report_text(metrics["val"]))
        if "test" in metrics:
            print(f"Test-Accuracy: {metrics['test']['accuracy']:.3f}   Test-Macro-F1: {metrics['test']['macro_f1']:.3f}")
        print(f"Ergebnisse in: {run_dir}")
    return metrics


def load_run_model(run_dir: str | Path):
    """Lädt ein gespeichertes Modell + labels.json + preprocess.json eines Laufs."""
    run_dir = Path(run_dir)
    model = keras.models.load_model(run_dir / "model.keras")
    labels = json.loads((run_dir / "labels.json").read_text(encoding="utf-8"))
    pp_path = run_dir / "preprocess.json"
    preprocess = json.loads(pp_path.read_text(encoding="utf-8")) if pp_path.exists() else None
    return model, labels, preprocess
