"""Synthetische Testdaten - damit die GESAMTE Pipeline läuft, bevor echte Bilder/Videos da sind.

Bilder:   stilisierter 3-Glieder-Roboterarm (Strichzeichnung) mit eindeutig definierter Pose
Bahnen:   ebener 2-Gelenk-Arm, Bewegungen im Gelenkraum (PTP), kartesisch gerade (LIN), Kreisbahn (CIRC),
          Stillstand/Zickzack/Stop-and-go (sonstiges)

Die Daten taugen NICHT für die Abgabe (die verlangt echte Roboterbilder), aber sie sind ideal, um
    - Code zu testen (pytest),
    - den Ablauf zu lernen (Notebooks), und
    - Hyperparameter-Skripte zu proben, bevor die GPU-/CPU-Zeit für echte Daten draufgeht.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from robotpose.config import MOTION_CLASSES, POSE_CLASSES
from robotpose.data.preprocess import write_image
from robotpose.motion.tracking import save_trajectory_csv


# =============================================================================
# Bilder
# =============================================================================
def _draw_arm(canvas: np.ndarray, base: tuple[float, float], lengths: tuple[float, float, float],
              angles: tuple[float, float, float], thickness: int, color: tuple[int, int, int]) -> None:
    """angles: absolute Winkel (rad) der drei Glieder; 0 = nach rechts, positiv = nach OBEN (Bildkoordinaten beachten)."""
    x, y = base
    pts = [(x, y)]
    for L, a in zip(lengths, angles):
        x, y = x + L * np.cos(a), y - L * np.sin(a)
        pts.append((x, y))
    cv2.rectangle(canvas, (int(base[0] - 14), int(base[1])), (int(base[0] + 14), int(base[1] + 12)), color, -1)
    for p0, p1 in zip(pts[:-1], pts[1:]):
        cv2.line(canvas, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), color, thickness, cv2.LINE_AA)
    for p in pts[:-1]:
        cv2.circle(canvas, (int(p[0]), int(p[1])), thickness // 2 + 3, color, -1, cv2.LINE_AA)
    cv2.circle(canvas, (int(pts[-1][0]), int(pts[-1][1])), thickness // 2 + 2, (0, 0, 255), -1, cv2.LINE_AA)


def synth_pose_image(label: str, rng: np.random.Generator, size: int = 160) -> np.ndarray:
    """Erzeugt ein Bild (BGR) für eine der POSE_CLASSES."""
    bg = int(rng.integers(150, 256))
    canvas = np.full((size, size, 3), bg, dtype=np.uint8)
    noise = rng.normal(0, 8, canvas.shape)
    canvas = np.clip(canvas.astype(float) + noise, 0, 255).astype(np.uint8)

    if label == "nichts_davon":
        for _ in range(int(rng.integers(1, 4))):  # irgendwelche Formen, kein Arm
            kind = rng.integers(0, 3)
            col = tuple(int(c) for c in rng.integers(0, 120, 3))
            if kind == 0:
                cv2.circle(canvas, tuple(int(v) for v in rng.integers(20, size - 20, 2)), int(rng.integers(8, 40)), col, -1)
            elif kind == 1:
                p0, p1 = rng.integers(0, size, 2), rng.integers(0, size, 2)
                cv2.rectangle(canvas, tuple(int(v) for v in p0), tuple(int(v) for v in p1), col, int(rng.integers(2, 6)))
            else:
                p0, p1 = rng.integers(0, size, 2), rng.integers(0, size, 2)
                cv2.line(canvas, tuple(int(v) for v in p0), tuple(int(v) for v in p1), col, int(rng.integers(2, 6)))
        return canvas

    base = (size * rng.uniform(0.3, 0.55), size * rng.uniform(0.78, 0.9))
    L1, L2, L3 = size * rng.uniform(0.30, 0.38), size * rng.uniform(0.28, 0.36), size * rng.uniform(0.10, 0.15)
    a1 = np.deg2rad(rng.uniform(55, 105))  # Oberarm zeigt grob nach oben
    if label == "ellbogen_oben":
        a2 = a1 - np.deg2rad(rng.uniform(70, 120))   # Unterarm knickt nach unten ab -> Ellbogen ist der höchste Punkt
        a3 = a2 + np.deg2rad(rng.uniform(-10, 10))   # Hand neutral
    elif label == "ellbogen_unten":
        a1 = np.deg2rad(rng.uniform(10, 40))         # Oberarm flach, Ellbogen tief
        a2 = a1 + np.deg2rad(rng.uniform(70, 120))   # Unterarm steigt steil auf
        a3 = a2 + np.deg2rad(rng.uniform(-10, 10))
    elif label == "handgelenk_oben":
        a2 = a1 - np.deg2rad(rng.uniform(25, 60))    # fast gestreckter Arm
        a3 = a2 + np.deg2rad(rng.uniform(60, 100))   # Hand knickt nach OBEN
    elif label == "handgelenk_unten":
        a2 = a1 - np.deg2rad(rng.uniform(25, 60))
        a3 = a2 - np.deg2rad(rng.uniform(60, 100))   # Hand knickt nach UNTEN
    else:
        raise ValueError(label)
    color = tuple(int(c) for c in rng.integers(0, 90, 3))
    _draw_arm(canvas, base, (L1, L2, L3), (a1, a2, a3), int(rng.integers(5, 10)), color)
    return canvas


def make_synthetic_image_dataset(out_root: str | Path, n_per_class: int = 40, seed: int = 0,
                                 classes: list[str] = POSE_CLASSES, size: int = 160) -> dict[str, int]:
    """Schreibt <out_root>/<klasse>/syn_<i>__1.png (gleiche Struktur wie data/roi/)."""
    rng = np.random.default_rng(seed)
    out_root = Path(out_root)
    counts = {}
    for cls in classes:
        for i in range(n_per_class):
            write_image(out_root / cls / f"syn_{cls}_{i:04d}__1.png", synth_pose_image(cls, rng, size))
        counts[cls] = n_per_class
    return counts


# =============================================================================
# Bahnen
# =============================================================================
def _smoothstep(n: int) -> np.ndarray:
    t = np.linspace(0, 1, n)
    return t * t * (3 - 2 * t)  # glockenförmige Geschwindigkeit wie bei echten Achsbewegungen


def _fk(q1: np.ndarray, q2: np.ndarray, L1: float, L2: float, base: np.ndarray) -> np.ndarray:
    x = base[0] + L1 * np.cos(q1) + L2 * np.cos(q1 + q2)
    y = base[1] - (L1 * np.sin(q1) + L2 * np.sin(q1 + q2))
    return np.column_stack([x, y])


def synth_trajectory(label: str, rng: np.random.Generator, n_frames: int | None = None,
                     noise: float = 1.0, img_size: int = 640) -> np.ndarray:
    """Erzeugt eine Bahn (N,2) in Pixeln für eine der MOTION_CLASSES."""
    n = n_frames or int(rng.integers(30, 90))
    base = np.array([img_size * 0.5, img_size * 0.9])
    L1, L2 = img_size * 0.3, img_size * 0.28
    s = _smoothstep(n)

    if label == "ptp":
        q1a, q1b = np.deg2rad(rng.uniform(20, 160, 2))
        q2a, q2b = np.deg2rad(rng.uniform(-150, -30, 2))
        while abs(q1b - q1a) + abs(q2b - q2a) < np.deg2rad(60):  # deutliche Bewegung erzwingen
            q1b, q2b = np.deg2rad(rng.uniform(20, 160)), np.deg2rad(rng.uniform(-150, -30))
        pts = _fk(q1a + (q1b - q1a) * s, q2a + (q2b - q2a) * s, L1, L2, base)
    elif label == "linear":
        p0 = rng.uniform(img_size * 0.15, img_size * 0.85, 2)
        ang, dist = rng.uniform(0, 2 * np.pi), rng.uniform(img_size * 0.2, img_size * 0.6)
        p1 = p0 + dist * np.array([np.cos(ang), np.sin(ang)])
        pts = p0 + (p1 - p0) * s[:, None]
    elif label == "zirkular":
        c = rng.uniform(img_size * 0.3, img_size * 0.7, 2)
        r = rng.uniform(img_size * 0.08, img_size * 0.3)
        a0 = rng.uniform(0, 2 * np.pi)
        sweep = np.deg2rad(rng.uniform(70, 320)) * rng.choice([-1, 1])
        a = a0 + sweep * s
        pts = c + r * np.column_stack([np.cos(a), np.sin(a)])
    elif label == "sonstiges":
        kind = rng.integers(0, 3)
        if kind == 0:   # Stillstand (nur Zittern)
            pts = np.repeat(rng.uniform(img_size * 0.2, img_size * 0.8, 2)[None, :], n, axis=0)
            noise = max(noise, 1.5)
        elif kind == 1:  # Zickzack
            k = int(rng.integers(3, 7))
            corners = rng.uniform(img_size * 0.15, img_size * 0.85, (k, 2))
            t = np.linspace(0, k - 1, n)
            pts = np.column_stack([np.interp(t, np.arange(k), corners[:, j]) for j in range(2)])
        else:            # Stop-and-go auf gerader Strecke
            p0 = rng.uniform(img_size * 0.15, img_size * 0.85, 2)
            p1 = rng.uniform(img_size * 0.15, img_size * 0.85, 2)
            prog = np.concatenate([_smoothstep(n // 3) * 0.5, np.full(n // 3, 0.5), 0.5 + 0.5 * _smoothstep(n - 2 * (n // 3))])
            pts = p0 + (p1 - p0) * prog[:, None]
    else:
        raise ValueError(label)
    return pts + rng.normal(0, noise, pts.shape)


def make_synthetic_trajectory_dataset(out_root: str | Path, n_per_class: int = 30, seed: int = 0,
                                      classes: list[str] = MOTION_CLASSES, fps: float = 30.0) -> dict[str, int]:
    """Schreibt <out_root>/<klasse>/syn_<i>.csv (gleiche Struktur wie data/trajectories/)."""
    rng = np.random.default_rng(seed)
    out_root = Path(out_root)
    for cls in classes:
        for i in range(n_per_class):
            pts = synth_trajectory(cls, rng)
            save_trajectory_csv(pts, fps, out_root / cls / f"syn_{cls}_{i:04d}.csv", label=cls, source="synthetic")
    return {cls: n_per_class for cls in classes}


def synth_trajectory_dataset_arrays(n_per_class: int = 30, seed: int = 0, classes: list[str] = MOTION_CLASSES,
                                    fps: float = 30.0) -> tuple[np.ndarray, np.ndarray]:
    """Direkt Merkmalsmatrix + Labels (ohne Dateien) - für Tests und schnelle Experimente."""
    from robotpose.motion.features import trajectory_to_vector
    rng = np.random.default_rng(seed)
    X, y = [], []
    for idx, cls in enumerate(classes):
        for _ in range(n_per_class):
            X.append(trajectory_to_vector(synth_trajectory(cls, rng), fps))
            y.append(idx)
    return np.vstack(X), np.asarray(y)
