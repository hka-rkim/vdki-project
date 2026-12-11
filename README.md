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

Robotermodelle (`configs/sim.yaml`): 70 Sechsachser mit echter CAD-Geometrie, eine pro Baureihe — FANUC, KUKA,
Yaskawa, Comau und Universal Robots aus den offiziellen Hersteller-Repos, ABB und Stäubli aus ROS-Industrial.
Die Repos werden beim ersten Rendern nach `~/.cache/vdki/robots/<owner>/<repo>` geklont; `vdki.sim.urdf` lädt
xacro/URDF ohne ROS-Installation (COLLADA-Meshes werden nach Farbe in .obj-Teile zerlegt). Fehlt einem Modell die
Lackierung, setzt `paint` die Herstellerfarbe.
Dazu kommen 15 SimReady-Modelle (OpenUSD, Hugging Face) von FANUC, Yaskawa MOTOMAN NEXT, Comau, Mecademic,
Addverb und Standard Bots (Quelle `hf:<owner>/<dataset>/<datei>`); `vdki.sim.usd` lädt sie in den Cache unter
`~/.cache/vdki/robots/hf/` und baut daraus Körper, Gelenke, Meshes und Materialfarben.
