"""Darstellungs-Hilfen für Notebooks und die Ausarbeitung (Beispielbilder, Zwischenschritte, Vergleichsplots)."""
from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


def _to_rgb(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2 or img.shape[-1] == 1:
        return cv2.cvtColor(img.squeeze(), cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def show_images(images: list[np.ndarray], titles: list[str] | None = None, cols: int = 4, size: float = 3.0,
                save_to: str | Path | None = None) -> None:
    """Raster aus Bildern (BGR/Graustufen). Optional als PNG speichern (für die Ausarbeitung)."""
    n = len(images)
    cols = min(cols, max(n, 1))
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(size * cols, size * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for i, img in enumerate(images):
        axes[i].imshow(_to_rgb(img))
        if titles and i < len(titles):
            axes[i].set_title(titles[i], fontsize=9)
    fig.tight_layout()
    if save_to:
        Path(save_to).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_to, dpi=150)
    plt.show()


def show_preprocess_steps(steps: dict[str, np.ndarray], save_to: str | Path | None = None) -> None:
    """Zwischenschritte aus preprocess.preprocess_steps anzeigen ("Beispielbilder für Zwischenschritte")."""
    show_images(list(steps.values()), list(steps.keys()), cols=len(steps), save_to=save_to)


def show_class_examples(processed_root: str | Path, classes: list[str], per_class: int = 4, seed: int = 0,
                        save_to: str | Path | None = None) -> None:
    """Je Klasse ein paar zufällige Beispiele - Pflichtabbildung für die Dateneigenschaften."""
    from robotpose.data.preprocess import list_images, read_image
    rng = np.random.default_rng(seed)
    images, titles = [], []
    for cls in classes:
        paths = list_images(Path(processed_root) / cls, recursive=False)
        if not paths:
            continue
        for p in rng.choice(paths, size=min(per_class, len(paths)), replace=False):
            images.append(read_image(p))
            titles.append(cls)
    show_images(images, titles, cols=per_class, save_to=save_to)


def plot_class_distribution(summary: dict, save_to: str | Path | None = None) -> None:
    """Balkendiagramm der Klassenverteilung je Split (aus split.write_split -> summary.json)."""
    classes = summary["classes"]
    splits = list(summary["splits"].keys())
    x = np.arange(len(classes))
    width = 0.8 / len(splits)
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, s in enumerate(splits):
        vals = [summary["splits"][s]["per_class"][c] for c in classes]
        ax.bar(x + i * width, vals, width, label=s)
    ax.set_xticks(x + width * (len(splits) - 1) / 2, classes, rotation=20)
    ax.set_ylabel("Anzahl Bilder")
    ax.set_title("Klassenverteilung je Split")
    ax.legend()
    fig.tight_layout()
    if save_to:
        Path(save_to).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_to, dpi=150)
    plt.show()


def plot_runs_comparison(df, metric: str = "val_acc", label_col: str = "name", save_to: str | Path | None = None) -> None:
    """Balkenvergleich aller Läufe aus experiments/runs/summary.csv (pandas.DataFrame)."""
    d = df.dropna(subset=[metric]).sort_values(metric, ascending=False)
    fig, ax = plt.subplots(figsize=(max(6, 0.5 * len(d)), 4))
    ax.bar(d[label_col].astype(str), d[metric].astype(float))
    ax.set_ylabel(metric)
    ax.set_ylim(0, 1.0)
    ax.set_title(f"Vergleich der Läufe ({metric})")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    for i, v in enumerate(d[metric].astype(float)):
        ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
    fig.tight_layout()
    if save_to:
        Path(save_to).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_to, dpi=150)
    plt.show()


def plot_trajectories(trajs: list[np.ndarray], labels: list[str], save_to: str | Path | None = None) -> None:
    """Mehrere Bahnen in einem Plot (y-Achse gespiegelt wie im Bild)."""
    fig, ax = plt.subplots(figsize=(6, 6))
    for pts, lab in zip(trajs, labels):
        ax.plot(pts[:, 0], pts[:, 1], marker=".", markersize=3, label=lab)
        ax.plot(pts[0, 0], pts[0, 1], "go")
        ax.plot(pts[-1, 0], pts[-1, 1], "rs")
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.legend()
    ax.set_title("Bahnen (grün = Start, rot = Ende)")
    fig.tight_layout()
    if save_to:
        Path(save_to).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_to, dpi=150)
    plt.show()
