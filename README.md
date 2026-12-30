# VdKI – Roboterposen und Bewegungen

Wir untersuchen, wie sich Posen und Bewegungen von Industrierobotern aus Bildern und Videos erkennen lassen.

## Einstieg

Installiere [uv](https://docs.astral.sh/uv/) und führe im Projektordner `uv sync` aus.
Das installiert die Bibliotheken für Training und Notebooks sowie die Entwicklungswerkzeuge.
Für Notebooks nutze `uv run marimo edit notebooks`.

| Ordner | Inhalt |
| --- | --- |
| [`src/vdki/data_generation/`](src/vdki/data_generation/README.md) | Optionale Datengenerierung und Qualitätsprüfung |
| `src/vdki/dataset/` | Dateipfade, Metadaten, Pose-Labels, Roboter-Splits und Manifestexport |
| `src/vdki/learning/` | Modelle, Training und Auswertung |
| `configs/` | YAML-Dateien für Datengenerierung, Training und Sweeps |
| `data/` | Lokale Daten, von Git ignoriert |

Jeder Befehl hat ein eigenes Modul im `cli/`-Ordner des zugehörigen Pakets.
Die [Befehle in `pyproject.toml`](pyproject.toml) verweisen direkt auf die jeweilige `main()`-Funktion.
Mit `--help` siehst du die verfügbaren Optionen, zum Beispiel `uv run vdki-export-manifest --help`.

## Experiment starten

Der Befehl `uv run vdki-train` startet [das Trainingsmodul](src/vdki/learning/cli/train.py).
Du kannst es auch mit `uv run python -m vdki.learning.cli.train` aufrufen.

Lege `manifest_bisector.jsonl` und die Composite-PNGs in `data/photos/run_01_composite/` ab.
Das Manifest folgt derselben Regel wie die Grafiken in Label Studio: Die Winkelhalbierende der
verlängerten Glieder zeigt mehr als 10° nach oben (`up`) oder unten (`down`), sonst gilt `none`.
Ältere `manifest.jsonl` enthalten Labels nach der früheren Regel (Neigung von Unterarm und Flansch).
Alternativ kann `VDKI_DATA` auf einen Datenordner mit derselben Struktur zeigen.
Für das Keypoint-Experiment genügt das Manifest.

Melde dich einmal mit `uv run wandb login` für das [Teamprojekt](https://wandb.ai/hka-rkim/vdki-project) an.
Ohne Login kannst du an jeden Trainingsbefehl `tracking=offline` anhängen.

```sh
uv run vdki-train experiment=01_baseline
uv run vdki-train experiment=02_keypoints
uv run vdki-train experiment=03_resnet50
uv run vdki-train experiment=04_dinov2
```

| Experiment | Eingabe und Modell |
| --- | --- |
| `01_baseline` | Eigenes CNN, 160 × 160 Pixel. Standard ohne Experimentangabe. |
| `02_keypoints` | MLP mit fünf bekannten 2D-Punkten aus der Simulation. Misst die Klassifikation bei perfekter Punktlokalisierung. |
| `03_resnet50` | ResNet50 mit ImageNet-Gewichten, 384 × 384 Pixel |
| `04_dinov2` | DINOv2 ViT-B/14, 224 × 224 Pixel |

Die Bildmodelle verwenden die bekannte Roboterbox mit 10 % Rand je Seite.
ResNet50 und DINOv2 laden ihre Startgewichte beim ersten Training herunter.
Alle Modelle verwenden dieselben Roboter-Splits. Eine Pose zählt nur, wenn Ellbogen und
Handgelenk stimmen. Der Testsatz bleibt für die abschließende Bewertung reserviert.

[Hydra](configs/training/training.yaml) kombiniert die [Experimentdatei](configs/training/experiment/)
mit Modell, Datensatz und Optimierer. Einzelne Werte lassen sich direkt ändern, etwa mit
`uv run vdki-train experiment=03_resnet50 optimizer.lr=0.00005`.

W&B gruppiert die Läufe nach Experiment. Unter `outputs/<Experiment>/<Zeitstempel>/`
liegen Konfiguration, CSV-Metriken und der Checkpoint mit dem kleinsten Validierungs-Loss.
Bilder und Gewichte bleiben lokal. Mit `uv run marimo edit notebooks/baseline.py`
kannst du die gespeicherten Läufe auswerten.

Optional startet `uv run wandb sweep --entity hka-rkim configs/sweeps/baseline.yaml`
die Einrichtung einer Parametersuche. Führe dann `uv run wandb agent <entity/project/sweep-id>`
mit der ausgegebenen ID aus. Der Sweep nutzt Online-Tracking.

## Vor dem Pull Request

Arbeite auf einem eigenen Branch und öffne einen Pull Request für `main`.
Merge erst nach dem Review durch eine zweite Person und grünen Checks. Siehe [Projektregeln](AGENTS.md).
GitHub Actions führt diese vier Prüfungen auch für Pull Requests und auf `main` aus.

```sh
uv run ruff format --check .
uv run ruff check .
uv run mypy src
uv run lint-imports
```

Zum automatischen Aufräumen nutze `uv run ruff check --fix .` und danach `uv run ruff format .`.
