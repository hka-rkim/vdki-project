# Datengenerierung

Führe die Befehle im Projektstamm aus. Installiere die zusätzlichen Python-Pakete
für Simulation, Bildverarbeitung und SAM mit `uv sync --extra data-generation`.
Ein späteres `uv sync` ohne das Extra entfernt diese Pakete wieder.

Die [Einstiegspunkte](cli/) lassen sich auch direkt als Module starten, zum Beispiel
`uv run --extra data-generation python -m vdki.data_generation.cli.composite_photos --help`.

## Vorschau mit Compositing

Für das Rendering brauchst du eine passende Grafiktreiber-Umgebung mit EGL.
Beim ersten Lauf werden Modelle und Hintergrundbilder heruntergeladen und unter
`~/.cache/vdki/` gespeichert.

```sh
uv run --extra data-generation vdki-render-viewports --run demo --robots ur5e --per-robot 2
uv run --extra data-generation vdki-composite-photos --run demo --out demo_comp
uv run vdki-export-manifest --run demo --photos demo_comp
```

Die Bilder und das Manifest liegen in `data/photos/demo_comp/`.
Der [Manifestexport](../dataset/cli/export_manifest.py) gehört zum Dataset-Paket.
Mit `uv run vdki-export-manifest --help` siehst du die Optionen für Filter und Roboter-Splits.
Der kleine Lauf dient zur Vorschau. Für getrennte Trainings-, Validierungs- und Testdaten
brauchst du mehrere Robotermodelle.

## Optional mit ComfyUI

ComfyUI und die FLUX-Modelle aus `configs/prompts.yaml` installierst du separat.
Das Skript nutzt einen laufenden Server oder startet ComfyUI aus `~/ComfyUI`.
Nach dem Rendern kannst du damit Fotos erzeugen und mit SAM prüfen.

```sh
uv run --extra data-generation vdki-generate-photos --run demo --photos demo_flux
uv run --extra data-generation vdki-check-photos --run demo --photos demo_flux
```

## Diagnosewerkzeuge

Rufe die Hilfe eines Werkzeugs mit `uv run --extra data-generation <Befehl> --help` auf.

| Befehl | Aufgabe |
| --- | --- |
| `vdki-bench-edit` | Laufzeiten für verschiedene Modelle, Schrittzahlen und Auflösungen messen |
| `vdki-make-grid` | Referenzbild und Ergebnisse aus `bench_results.json` nebeneinander anzeigen |
| `vdki-bench-geometry-lock` | Verfahren zum Erhalt der Robotergeometrie vergleichen |
| `vdki-visualize-geometry-lock` | Vergleichsbilder mit und ohne Markierungen erzeugen |
| `vdki-compare-variants` | Fotovarianten derselben Viewports gegenüberstellen |
| `vdki-review-sheet` | Roboterkontur und Gelenkpunkte auf den erzeugten Fotos prüfen |
