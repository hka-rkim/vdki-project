"""Bildvorverarbeitung mit OpenCV (Aufgabe 1.4).

Wichtig: Die Funktion `preprocess_image` wird sowohl beim Erzeugen der
Trainingsdaten als auch später im Live-System (Teil 3) verwendet.
Nur so sieht das Netz im Betrieb exakt dieselbe Art von Bildern wie im Training.

Pipeline (konfigurierbar):
    1. optional: Graustufen
    2. optional: CLAHE (lokaler Kontrastausgleich, hilft bei ungleichmäßigem Licht)
    3. optional: Weichzeichnen (Rauschen reduzieren)
    4. Letterbox-Resize: Seitenverhältnis bleibt erhalten, Rest wird aufgefüllt
       (ein verzerrter Roboterarm sähe sonst anders aus als in Wirklichkeit)
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from robotpose.config import DEFAULT_IMAGE_SIZE, IMAGE_EXTENSIONS


@dataclass
class PreprocessConfig:
    """Alle Stellschrauben der Vorverarbeitung an einem Ort (wird mit dem Modell gespeichert)."""

    image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE  # (Höhe, Breite)
    grayscale: bool = False
    clahe: bool = False
    clahe_clip_limit: float = 2.0
    blur_kernel: int = 0           # 0 = aus, sonst ungerade Zahl (3, 5, ...)
    pad_color: int = 0             # Füllfarbe beim Letterboxing (0 = schwarz)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["image_size"] = list(self.image_size)
        return d

    @classmethod
    def from_dict(cls, d: dict | None) -> "PreprocessConfig":
        if not d:
            return cls()
        d = dict(d)
        if "image_size" in d:
            d["image_size"] = tuple(d["image_size"])
        return cls(**d)


def letterbox_resize(img: np.ndarray, size: tuple[int, int], pad_color: int = 0) -> np.ndarray:
    """Skaliert auf `size`=(H, W) ohne Verzerrung und füllt die Ränder auf."""
    target_h, target_w = size
    h, w = img.shape[:2]
    scale = min(target_w / w, target_h / h)
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(img, (new_w, new_h), interpolation=interpolation)

    if img.ndim == 3:
        canvas = np.full((target_h, target_w, img.shape[2]), pad_color, dtype=img.dtype)
    else:
        canvas = np.full((target_h, target_w), pad_color, dtype=img.dtype)
    top = (target_h - new_h) // 2
    left = (target_w - new_w) // 2
    canvas[top : top + new_h, left : left + new_w] = resized
    return canvas


def apply_clahe(img: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
    """Kontrastausgleich. Bei Farbbildern nur auf dem Helligkeitskanal (LAB-Farbraum)."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    if img.ndim == 2:
        return clahe.apply(img)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def preprocess_image(img_bgr: np.ndarray, cfg: PreprocessConfig | None = None) -> np.ndarray:
    """Wendet die komplette Vorverarbeitung auf EIN Bild (BGR, uint8) an.

    Rückgabe: uint8-Bild der Größe cfg.image_size, 1 Kanal (grayscale) oder 3 Kanäle (BGR).
    Die Normierung auf [0, 1] passiert erst im Modell (Rescaling-Layer) -> siehe models/cnn.py.
    """
    cfg = cfg or PreprocessConfig()
    out = img_bgr
    if cfg.grayscale and out.ndim == 3:
        out = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    if cfg.clahe:
        out = apply_clahe(out, cfg.clahe_clip_limit)
    if cfg.blur_kernel and cfg.blur_kernel >= 3:
        k = cfg.blur_kernel | 1  # ungerade erzwingen
        out = cv2.GaussianBlur(out, (k, k), 0)
    out = letterbox_resize(out, cfg.image_size, cfg.pad_color)
    if out.ndim == 2:
        out = out[:, :, np.newaxis]
    return out


def preprocess_steps(img_bgr: np.ndarray, cfg: PreprocessConfig) -> dict[str, np.ndarray]:
    """Gibt jeden Zwischenschritt zurück - für die Ausarbeitung ("Beispielbilder für Zwischenschritte")."""
    steps: dict[str, np.ndarray] = {"0_original": img_bgr}
    cur = img_bgr
    if cfg.grayscale:
        cur = cv2.cvtColor(cur, cv2.COLOR_BGR2GRAY)
        steps["1_graustufen"] = cur
    if cfg.clahe:
        cur = apply_clahe(cur, cfg.clahe_clip_limit)
        steps["2_clahe"] = cur
    if cfg.blur_kernel and cfg.blur_kernel >= 3:
        k = cfg.blur_kernel | 1
        cur = cv2.GaussianBlur(cur, (k, k), 0)
        steps["3_blur"] = cur
    cur = letterbox_resize(cur, cfg.image_size, cfg.pad_color)
    steps["4_letterbox_resize"] = cur
    return steps


def read_image(path: str | Path) -> np.ndarray:
    """Liest ein Bild robust ein (auch bei Umlauten im Pfad - cv2.imread kann das unter Windows nicht)."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Bild konnte nicht gelesen werden: {path}")
    return img


def write_image(path: str | Path, img: np.ndarray) -> None:
    """Schreibt ein Bild robust (Umlaute im Pfad, Ordner wird angelegt)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix or ".png", img)
    if not ok:
        raise ValueError(f"Bild konnte nicht kodiert werden: {path}")
    buf.tofile(str(path))


def list_images(folder: str | Path, recursive: bool = True) -> list[Path]:
    """Alle Bilddateien in einem Ordner (sortiert, damit Reihenfolge reproduzierbar ist)."""
    folder = Path(folder)
    it: Iterable[Path] = folder.rglob("*") if recursive else folder.glob("*")
    return sorted(p for p in it if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def preprocess_folder(
    src_root: str | Path,
    dst_root: str | Path,
    cfg: PreprocessConfig,
    classes: list[str],
    overwrite: bool = False,
) -> dict[str, int]:
    """Verarbeitet data/roi/<klasse>/*.jpg -> data/processed/<klasse>/*.png.

    Rückgabe: Anzahl verarbeiteter Bilder je Klasse (für das Protokoll der Dateneigenschaften).
    """
    src_root, dst_root = Path(src_root), Path(dst_root)
    counts: dict[str, int] = {}
    for cls in classes:
        src_dir = src_root / cls
        if not src_dir.is_dir():
            counts[cls] = 0
            continue
        n = 0
        for img_path in list_images(src_dir, recursive=False):
            dst_path = dst_root / cls / (img_path.stem + ".png")
            if dst_path.exists() and not overwrite:
                n += 1
                continue
            img = read_image(img_path)
            write_image(dst_path, preprocess_image(img, cfg))
            n += 1
        counts[cls] = n
    return counts
