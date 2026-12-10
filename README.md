# VdKI Projekt

Erkennung von Roboterposen (Bilder) und Roboterbewegungen (Videos) an 6-Achs-Industrierobotern.

## Setup

```sh
uv sync                        # Umgebung + Abhängigkeiten installieren
uv run marimo edit notebooks   # Notebooks öffnen
uv add <paket>                 # Abhängigkeit hinzufügen
```

## Synthetische Trainingsdaten

Zwei Schritte nacheinander, verknüpft über die Bild-ID (Layout siehe `src/vdki/dataset.py`):

```sh
# 1. MuJoCo: Roboter in zufälligen Posen rendern + Labels (Maske, Tiefe, Keypoints, Gelenkwinkel)
uv run scripts/render_viewports.py --config configs/sim.yaml --run run01

# 2. FLUX 3 Klein via ComfyUI: Viewports -> realistische Fotos
#    (startet ComfyUI aus ~/ComfyUI selbst, falls es nicht läuft, und stoppt es danach)
uv run scripts/generate_photos.py --run run01 --prompts configs/prompts.yaml
```

Paket `vdki` (`src/vdki/`): `sim` (MuJoCo), `comfy` (ComfyUI-Client), `training` (CNN), `dataset` (gemeinsames Datenformat).
