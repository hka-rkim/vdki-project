"""Data Augmentation (Punkt 3 der Ausarbeitung: "eigene oder innerhalb CNNs").

Grundregel: Nur Veränderungen, die das LABEL NICHT ändern!
    erlaubt:   horizontal spiegeln (ein gespiegelter Roboter hat den Ellbogen immer noch oben),
               kleine Drehungen, Zoom, Verschiebung, Helligkeit/Kontrast, Rauschen
    VERBOTEN:  vertikal spiegeln oder um 180° drehen -> aus "oben" würde "unten"!

Zwei Varianten:
    1. `build_keras_augmentation`: Augmentierung als Layer IM Modell (jede Epoche andere Zufallsvarianten,
       nur beim Training aktiv). Das ist der Standardweg.
    2. `augment_image_cv`: eigene OpenCV-Augmentierung für Beispielbilder in der Ausarbeitung oder
       um den Datensatz offline zu vergrößern (Dateien auf Platte).
"""
from __future__ import annotations

import numpy as np
import cv2

try:  # Keras 3 (wird mit TensorFlow >= 2.16 installiert)
    import keras
except ImportError:  # pragma: no cover
    from tensorflow import keras  # type: ignore

AUG_LEVELS = ("none", "light", "strong")


def build_keras_augmentation(level: str = "light", seed: int = 42) -> "keras.Sequential":
    """Gibt ein Sequential-Modell mit Augmentierungs-Layern zurück (level: none|light|strong)."""
    if level not in AUG_LEVELS:
        raise ValueError(f"level muss eines von {AUG_LEVELS} sein, nicht '{level}'")
    layers: list = []
    if level == "none":
        return keras.Sequential(layers, name="augmentation_none")
    strong = level == "strong"
    layers = [
        keras.layers.RandomFlip("horizontal", seed=seed),
        keras.layers.RandomRotation(0.08 if strong else 0.03, fill_mode="constant", seed=seed),  # Anteil von 360°
        keras.layers.RandomZoom(0.2 if strong else 0.1, fill_mode="constant", seed=seed),
        keras.layers.RandomTranslation(0.1 if strong else 0.05, 0.1 if strong else 0.05,
                                       fill_mode="constant", seed=seed),
        keras.layers.RandomBrightness(0.25 if strong else 0.1, value_range=(0.0, 1.0), seed=seed),
        keras.layers.RandomContrast(0.3 if strong else 0.1, seed=seed),
    ]
    return keras.Sequential(layers, name=f"augmentation_{level}")


def augment_image_cv(img: np.ndarray, rng: np.random.Generator | None = None, strength: float = 1.0) -> np.ndarray:
    """Eigene, label-erhaltende Zufallsaugmentierung eines uint8-Bildes (BGR oder Graustufen)."""
    rng = rng or np.random.default_rng()
    h, w = img.shape[:2]
    out = img.copy()

    if rng.random() < 0.5:                                   # horizontal spiegeln
        out = cv2.flip(out, 1)

    angle = rng.uniform(-12, 12) * strength                  # kleine Drehung + Zoom + Verschiebung
    scale = rng.uniform(1 - 0.12 * strength, 1 + 0.12 * strength)
    tx, ty = rng.uniform(-0.06, 0.06, size=2) * strength * np.array([w, h])
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    m[:, 2] += (tx, ty)
    out = cv2.warpAffine(out, m, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    alpha = rng.uniform(1 - 0.25 * strength, 1 + 0.25 * strength)   # Kontrast
    beta = rng.uniform(-25, 25) * strength                            # Helligkeit
    out = cv2.convertScaleAbs(out, alpha=alpha, beta=beta)

    if rng.random() < 0.3:                                   # leichtes Rauschen
        noise = rng.normal(0, 6 * strength, out.shape)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return out


def augmentation_grid(img: np.ndarray, n: int = 8, seed: int = 0, cols: int = 4) -> np.ndarray:
    """Erzeugt ein Raster mit Original + (n-1) Augmentierungen - Beispielbild für die Ausarbeitung."""
    rng = np.random.default_rng(seed)
    tiles = [img] + [augment_image_cv(img, rng) for _ in range(n - 1)]
    if img.ndim == 2:
        tiles = [cv2.cvtColor(t, cv2.COLOR_GRAY2BGR) for t in tiles]
    rows = [np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)]
    width = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, width - r.shape[1]), (0, 0))) for r in rows]
    return np.vstack(rows)
