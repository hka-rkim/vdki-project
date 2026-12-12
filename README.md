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
| `src/vdki/learning/` | Platz für das Training, bisher nur Grundstruktur |
| `scripts/` | Ausführbare Programme und Diagnosewerkzeuge |
| `configs/` | YAML-Dateien für Simulation und Bildgenerierung |
| `data/` | Lokale Daten, von Git ignoriert |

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
