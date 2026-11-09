"""Auswertung: Konfusionsmatrix, Kennzahlen, Lernkurven (Pflichtbestandteile der Ausarbeitung).

Bewusst mit numpy "von Hand" implementiert, damit klar ist, was die Zahlen bedeuten:
    Precision(k) = richtig als k erkannt / alles, was als k erkannt wurde      ("Wie oft stimmt die Vorhersage k?")
    Recall(k)    = richtig als k erkannt / alle echten k                       ("Wie viele echte k finden wir?")
    F1(k)        = harmonisches Mittel aus Precision und Recall
    Accuracy     = Anteil insgesamt richtiger Vorhersagen (bei unausgewogenen Klassen irreführend!)
    Macro-F1     = Mittelwert der F1 über alle Klassen (jede Klasse zählt gleich viel)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    """cm[i, j] = Anzahl Beispiele mit wahrer Klasse i, die als Klasse j vorhergesagt wurden."""
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)):
        cm[t, p] += 1
    return cm


def metrics_from_confusion(cm: np.ndarray, classes: list[str]) -> dict:
    cm = np.asarray(cm, dtype=float)
    tp = np.diag(cm)
    pred_pos = cm.sum(axis=0)
    true_pos = cm.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(pred_pos > 0, tp / pred_pos, 0.0)
        recall = np.where(true_pos > 0, tp / true_pos, 0.0)
        f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0.0)
    total = cm.sum()
    return {
        "accuracy": float(tp.sum() / total) if total else 0.0,
        "macro_f1": float(f1.mean()),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "n_samples": int(total),
        "per_class": {
            c: {"precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]),
                "support": int(true_pos[i])}
            for i, c in enumerate(classes)
        },
    }


def classification_report_text(metrics: dict) -> str:
    lines = [f"{'Klasse':<20}{'Precision':>10}{'Recall':>10}{'F1':>10}{'Anzahl':>8}"]
    for c, m in metrics["per_class"].items():
        lines.append(f"{c:<20}{m['precision']:>10.3f}{m['recall']:>10.3f}{m['f1']:>10.3f}{m['support']:>8d}")
    lines.append("-" * 58)
    lines.append(f"{'Accuracy':<20}{metrics['accuracy']:>40.3f}")
    lines.append(f"{'Macro-F1':<20}{metrics['macro_f1']:>40.3f}")
    return "\n".join(lines)


def plot_confusion_matrix(cm: np.ndarray, classes: list[str], path: str | Path, title: str = "Konfusionsmatrix",
                          normalize: bool = False) -> None:
    cm = np.asarray(cm)
    data = cm.astype(float)
    if normalize:
        row_sum = data.sum(axis=1, keepdims=True)
        data = np.divide(data, row_sum, out=np.zeros_like(data), where=row_sum > 0)
    fig, ax = plt.subplots(figsize=(1.2 * len(classes) + 2, 1.0 * len(classes) + 2))
    im = ax.imshow(data, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("vorhergesagt")
    ax.set_ylabel("wahr")
    ax.set_title(title)
    thresh = data.max() / 2 if data.size else 0
    for i in range(len(classes)):
        for j in range(len(classes)):
            txt = f"{data[i, j]:.2f}" if normalize else f"{int(cm[i, j])}"
            ax.text(j, i, txt, ha="center", va="center", color="white" if data[i, j] > thresh else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_history(history: dict[str, list[float]], path: str | Path, title: str = "",
                 phase_boundary: int | None = None) -> None:
    """Loss- und Accuracy-Kurven (Training vs. Validierung). phase_boundary = Epoche, ab der Fine-Tuning begann."""
    epochs = range(1, len(history.get("loss", [])) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, label in ((axes[0], "loss", "Loss"), (axes[1], "accuracy", "Accuracy")):
        if key in history:
            ax.plot(epochs, history[key], label=f"Training {label}")
        if f"val_{key}" in history:
            ax.plot(epochs, history[f"val_{key}"], label=f"Validierung {label}")
        if phase_boundary:
            ax.axvline(phase_boundary + 0.5, color="gray", linestyle="--", label="Fine-Tuning ab hier")
        ax.set_xlabel("Epoche")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
        ax.legend()
    if "accuracy" in history:
        axes[1].set_ylim(0, 1.02)
    fig.suptitle(title)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def best_epoch_info(history: dict[str, list[float]], monitor: str = "val_loss") -> dict:
    vals = history.get(monitor)
    if not vals:
        return {"epochs_trained": len(history.get("loss", []))}
    arr = np.asarray(vals, dtype=float)
    idx = int(np.nanargmin(arr)) if "loss" in monitor else int(np.nanargmax(arr))
    info = {"epochs_trained": len(arr), "best_epoch": idx + 1, f"best_{monitor}": float(arr[idx])}
    for k in ("val_accuracy", "accuracy", "loss", "val_loss"):
        if k in history and len(history[k]) > idx:
            info[f"{k}_at_best"] = float(history[k][idx])
    return info


def predict_classes(model, x: np.ndarray, batch_size: int = 64) -> tuple[np.ndarray, np.ndarray]:
    probs = model.predict(x, batch_size=batch_size, verbose=0)
    return probs, probs.argmax(axis=1)


def evaluate_split(model, x: np.ndarray, y: np.ndarray, classes: list[str], out_dir: str | Path, tag: str) -> dict:
    """Vorhersagen, Konfusionsmatrix (PNG, roh + normiert) und Kennzahlen für einen Split."""
    out_dir = Path(out_dir)
    _, pred = predict_classes(model, x)
    cm = confusion_matrix(y, pred, len(classes))
    metrics = metrics_from_confusion(cm, classes)
    metrics["confusion_matrix"] = cm.tolist()
    plot_confusion_matrix(cm, classes, out_dir / f"confusion_matrix_{tag}.png", f"Konfusionsmatrix ({tag})")
    plot_confusion_matrix(cm, classes, out_dir / f"confusion_matrix_{tag}_normiert.png",
                          f"Konfusionsmatrix normiert ({tag})", normalize=True)
    (out_dir / f"classification_report_{tag}.txt").write_text(classification_report_text(metrics), encoding="utf-8")
    return metrics


def plot_misclassified(x: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray, classes: list[str],
                       path: str | Path, max_images: int = 16) -> int:
    """Zeigt falsch klassifizierte Bilder - sehr hilfreich für die INTERPRETATION der Ergebnisse."""
    wrong = np.where(y_true != y_pred)[0][:max_images]
    if len(wrong) == 0:
        return 0
    cols = min(4, len(wrong))
    rows = int(np.ceil(len(wrong) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, i in zip(axes, wrong):
        img = x[i]
        if img.ndim == 3 and img.shape[-1] == 3:
            img = img[:, :, ::-1]  # BGR -> RGB für matplotlib
        ax.imshow(img.squeeze(), cmap="gray" if img.shape[-1] == 1 else None)
        ax.set_title(f"wahr: {classes[y_true[i]]}\nvorhergesagt: {classes[y_pred[i]]}", fontsize=8)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return len(wrong)
