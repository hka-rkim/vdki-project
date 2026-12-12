# VdKI – Roboterposen und Bewegungen

Wir untersuchen, wie sich Posen und Bewegungen von Industrierobotern aus Bildern und Videos erkennen lassen.

## Einstieg

Installiere [uv](https://docs.astral.sh/uv/) und führe im Projektordner `uv sync` aus.
Das installiert die Bibliotheken für Training und Notebooks sowie die Entwicklungswerkzeuge.
Für Notebooks nutze `uv run marimo edit notebooks`.

| Ordner | Inhalt |
| --- | --- |
| [`src/vdki/data_generation/`](src/vdki/data_generation/README.md) | Optionale Datengenerierung und Qualitätsprüfung |
| `src/vdki/dataset/` | Dateipfade, Metadaten, Pose-Labels und Roboter-Splits |
| `src/vdki/learning/` | CNN, Training und Auswertung |
| `scripts/` | Ausführbare Programme und Diagnosewerkzeuge |
| `configs/` | YAML-Dateien für Datengenerierung, Training und Sweeps |
| `data/` | Lokale Daten, von Git ignoriert |

## Baseline trainieren

Lege die Composite-PNGs und `manifest.jsonl` in `data/photos/run_01_composite/` ab.
Alternativ kann `VDKI_DATA` auf einen anderen Datenordner mit derselben Struktur zeigen.

Das Training protokolliert Metriken, Konfiguration und Laufzeitinformationen im
[privaten W&B-Projekt](https://wandb.ai/hka-rkim/vdki-project). Dafür brauchst du Zugang
zum Team `hka-rkim`. Bilder und Modellgewichte bleiben lokal.
Ohne Teamzugang oder für lokale Läufe genügt `uv run scripts/train.py tracking=offline` ohne Login.

```sh
uv run wandb login  # einmalig mit deinem eigenen Konto
uv run scripts/train.py
uv run marimo edit notebooks/baseline.py
```

Das CNN nutzt quadratische Ausschnitte der bekannten Roboterboxen mit 10 % Rand je Seite
(160 × 160 Pixel, RGB auf −1 bis 1 skaliert). Es sagt Ellbogen und Handgelenk getrennt
vorher. Eine Pose zählt nur, wenn beide stimmen. Die Roboter-Splits kommen aus dem Manifest.
Der Testsatz bleibt für die abschließende Bewertung reserviert.

[Hydra](configs/training/training.yaml) setzt die Standardwerte. Einzelne Werte kannst du
mit `uv run scripts/train.py optimizer.lr=0.0001 model.dropout=0.2` ändern.
Unter `outputs/<Datum>/<Uhrzeit>/` liegen die Konfiguration, CSV-Metriken, der Checkpoint
mit dem kleinsten Validierungs-Loss und die lokalen W&B-Logs.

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
uv run mypy src scripts
uv run lint-imports
```

Zum automatischen Aufräumen nutze `uv run ruff check --fix .` und danach `uv run ruff format .`.
