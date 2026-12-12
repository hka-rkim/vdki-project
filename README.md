# VdKI – Roboterposen und Bewegungen

Wir erzeugen beschriftete Bilder von Industrierobotern für die Erkennung von Posen und Bewegungen.

## Einstieg

Installiere [uv](https://docs.astral.sh/uv/) und führe im Projektordner `uv sync` aus.
Für Notebooks nutze `uv run marimo edit notebooks`.

| Ordner | Inhalt |
| --- | --- |
| `src/vdki/data_generation/` | MuJoCo-Simulation, Bilderzeugung und SAM-Prüfung |
| `src/vdki/dataset/` | Dateipfade, Metadaten, Pose-Labels und Roboter-Splits |
| `src/vdki/learning/` | Platz für das Training, bisher nur Grundstruktur |
| `scripts/` | Ausführbare Programme und Diagnosewerkzeuge |
| `configs/` | YAML-Dateien für Simulation und Bildgenerierung |
| `data/` | Lokale Daten, von Git ignoriert |

## Erste Bilder erzeugen

Für das Rendering brauchst du eine passende Grafiktreiber-Umgebung mit EGL.
Beim ersten Lauf werden Modelle und Hintergrundbilder heruntergeladen und unter
`~/.cache/vdki/` gespeichert.

```sh
uv run scripts/render_viewports.py --run demo --robots ur5e --per-robot 2
uv run scripts/composite_photos.py --run demo --out demo_comp
uv run scripts/export_manifest.py --run demo --photos demo_comp
```

Die Bilder und das Manifest liegen in `data/photos/demo_comp/`.
Der kleine Lauf dient zur Vorschau. Für getrennte Trainings-, Validierungs- und Testdaten
brauchst du mehrere Robotermodelle.

Alternativ erzeugt `uv run scripts/generate_photos.py --run demo --photos demo_flux`
Fotos mit FLUX. Dafür brauchst du ComfyUI mit den Modellen aus `configs/prompts.yaml`.
Das Skript kann ComfyUI aus `~/ComfyUI` starten. Mit
`uv run scripts/check_photos.py --run demo --photos demo_flux` prüfst du die Bilder mit SAM.

## Vor dem Pull Request

Arbeite auf einem eigenen Branch und beachte die [Projektregeln](AGENTS.md).
GitHub Actions führt diese vier Prüfungen auch für Pull Requests und auf `main` aus.

```sh
uv run ruff format --check .
uv run ruff check .
uv run mypy src scripts
uv run lint-imports
```

Zum automatischen Aufräumen nutze `uv run ruff check --fix .` und danach `uv run ruff format .`.
