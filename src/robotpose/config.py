"""Zentrale Konfiguration: Klassen, Farben, Pfade.

Alles, was an mehreren Stellen gebraucht wird, steht genau EINMAL hier.
Wer z. B. eine Klasse umbenennt, macht das nur in dieser Datei.
"""
from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Pfade
# ---------------------------------------------------------------------------
# Projektwurzel = Ordner, der README.md, src/, data/ ... enthält.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Datenordner kann per Umgebungsvariable umgebogen werden, falls ein
# Teammitglied die Daten woanders liegen hat (z. B. auf externer Platte):
#   PowerShell:  $env:ROBOTPOSE_DATA_DIR = "D:\rkim_daten"
DATA_DIR = Path(os.environ.get("ROBOTPOSE_DATA_DIR", PROJECT_ROOT / "data"))

RAW_DIR = DATA_DIR / "raw"                 # Original-Bilder (unverändert!)
ROI_DIR = DATA_DIR / "roi"                 # ausgeschnittene Posen, je Klasse ein Unterordner
PROCESSED_DIR = DATA_DIR / "processed"     # vorverarbeitet (feste Größe), je Klasse ein Unterordner
SPLITS_DIR = DATA_DIR / "splits"           # train/val/test-Listen (CSV)
MANIFEST_DIR = DATA_DIR / "manifests"      # Tabellen: Herkunft, Lizenz, Label je Bild
VIDEO_DIR = DATA_DIR / "videos"            # Videoschnipsel der Roboterbewegungen (Teil 2)
TRAJECTORY_DIR = DATA_DIR / "trajectories" # extrahierte Bahnen (CSV) aus den Videos
SYNTHETIC_DIR = DATA_DIR / "synthetic"     # künstliche Testdaten (nur zum Pipeline-Test)

EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
RUNS_DIR = EXPERIMENTS_DIR / "runs"
CONFIGS_DIR = EXPERIMENTS_DIR / "configs"
MODELS_DIR = PROJECT_ROOT / "models"
REPORT_FIG_DIR = PROJECT_ROOT / "report" / "figures"

# ---------------------------------------------------------------------------
# Teil 1: statische Posen (Reihenfolge = Index des Labels im Netz!)
# ---------------------------------------------------------------------------
POSE_CLASSES: list[str] = [
    "handgelenk_oben",
    "handgelenk_unten",
    "ellbogen_oben",
    "ellbogen_unten",
    "nichts_davon",
]
POSE_LABELS_DE: dict[str, str] = {
    "handgelenk_oben": "Handgelenk oben",
    "handgelenk_unten": "Handgelenk unten",
    "ellbogen_oben": "Ellbogen oben",
    "ellbogen_unten": "Ellbogen unten",
    "nichts_davon": "Nichts davon",
}

# ---------------------------------------------------------------------------
# Teil 2: Bewegungen
# ---------------------------------------------------------------------------
MOTION_CLASSES: list[str] = ["ptp", "linear", "zirkular", "sonstiges"]
MOTION_LABELS_DE: dict[str, str] = {
    "ptp": "PTP (Punkt-zu-Punkt)",
    "linear": "Gerade Linie (LIN)",
    "zirkular": "Zirkulaer (CIRC)",
    "sonstiges": "Sonstiges",
}

# ---------------------------------------------------------------------------
# Farben für Teil 3 (OpenCV arbeitet in BGR, nicht RGB!)
# ---------------------------------------------------------------------------
POSE_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "handgelenk_oben": (0, 200, 0),      # grün
    "handgelenk_unten": (0, 140, 255),   # orange
    "ellbogen_oben": (255, 120, 0),      # blau
    "ellbogen_unten": (200, 0, 200),     # magenta
    "nichts_davon": (128, 128, 128),     # grau
}
MOTION_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "ptp": (0, 255, 255),       # gelb
    "linear": (255, 255, 0),    # cyan
    "zirkular": (0, 0, 255),    # rot
    "sonstiges": (255, 255, 255),  # weiß
}

# ---------------------------------------------------------------------------
# Standardwerte für die Bildverarbeitung
# ---------------------------------------------------------------------------
DEFAULT_IMAGE_SIZE: tuple[int, int] = (128, 128)   # (Höhe, Breite)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}

RANDOM_SEED = 42


def class_index(name: str, classes: list[str]) -> int:
    """Gibt den Index einer Klasse zurück und liefert eine verständliche Fehlermeldung."""
    try:
        return classes.index(name)
    except ValueError as exc:
        raise ValueError(f"Unbekannte Klasse '{name}'. Erlaubt: {classes}") from exc
