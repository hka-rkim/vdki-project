# 02 – Vorgehen Teil 1: Statische Roboterposen mit CNN

Ziel: Aus einem Bild eines 6-Achs-Roboters die Klasse **Handgelenk oben / Handgelenk unten / Ellbogen oben /
Ellbogen unten / Nichts davon** erkennen. Ablauf in 7 Schritten – jeder Schritt hat ein Skript, ein Ergebnis und
einen Eintrag für die Ausarbeitung.

```
Bilder sammeln ─> ROI ausschneiden ─> Vorverarbeiten ─> Split ─> Baseline-CNN ─> Hyperparameter-Studie ─> Transfer Learning (3×)
   data/raw        data/roi/<kl>       data/processed    splits/v1   runs/…        runs/… + LOG              runs/…
```

---

## Schritt 1 – Bilder sammeln (Aufgabe 1.2)

Details, Quellen, Rechtliches und Labeling-Regeln: `docs/06_Datensammlung_Leitfaden.md`.
Kurzfassung:
- Ablage: `data/raw/<quelle>/<datei>.jpg` (Quelle = `web_hersteller`, `web_messe`, `labor_kuka`, …). **Originale nie verändern.**
- Jede Datei bekommt einen eindeutigen Namen ohne Leerzeichen/Umlaute (`web_kuka_0012.jpg`).
- Herkunft im Manifest `data/manifests/bilder_quellen.csv` (Datei, URL/Quelle, Lizenz/Hinweis, Datum, Sammler).
- Ziel: ≥ 150 Bilder je Klasse nach dem Zuschneiden, unterschiedliche Roboter/Farben/Hintergründe/Blickwinkel.

## Schritt 2 – ROI ausschneiden und labeln (Aufgabe 1.3)

```powershell
python scripts/roi_tool.py                  # alle Bilder in data/raw
python scripts/roi_tool.py --skip-done      # nur neue Bilder
```
- Rechteck ziehen, ENTER, Zifferntaste = Klasse (`1=handgelenk_oben … 5=nichts_davon`), `n` nächstes Bild, `q` Ende.
- Ergebnis: `data/roi/<klasse>/<quelle>__<n>.jpg` + `data/manifests/roi_manifest.csv` (Box, Label, wer, wann).
- Ein Quellbild darf mehrere ROIs liefern (z. B. Ellbogen-Ausschnitt und Handgelenk-Ausschnitt). Der Dateiname
  `quelle__n` sorgt dafür, dass alle Zuschnitte eines Bildes später im selben Split landen (kein Leakage).
- Optional automatische Vorschläge: `--propose` (Hintergrundsubtraktion, nur bei ruhigem Hintergrund) oder eigener
  Detektor über `propose_boxes` in `roi.py` (YOLO wäre hier erlaubt – nur fürs Finden).

**Qualitätscheck (Pflicht für die 20 % „Daten“):** 20 zufällige Bilder von allen vier Personen unabhängig labeln →
Übereinstimmung berechnen. Unter 90 % → Labeling-Regel nachschärfen, Beispielbilder ergänzen.

## Schritt 3 – Vorverarbeitung (Aufgabe 1.4)

```powershell
python scripts/preprocess.py --size 128                       # Standard (Farbe)
python scripts/preprocess.py --size 128 --grayscale --clahe --dst data/processed_gray
```
Was passiert (`preprocess.py`): optional Graustufen → optional CLAHE (Kontrastausgleich) → optional Glätten →
**Letterbox-Resize** (Seitenverhältnis bleibt, Ränder schwarz). Die Parameter werden in
`data/processed/preprocess_config.json` gespeichert und wandern später mit jedem Modell mit.

Für die Ausarbeitung: Zwischenschritte eines Beispielbildes (`notebooks/01_Daten_sichten.ipynb` → `show_preprocess_steps`)
und ein Augmentierungsraster (`augmentation_grid`).

## Schritt 4 – Split

```powershell
python scripts/make_split.py --name v1
```
70/15/15, gruppiert nach Quellbild, stratifiziert. Druckt die Verteilungstabelle (→ Ausarbeitung „Dateneigenschaften“).
Varianten (z. B. Graustufen) bekommen eigene Namen: `--name v1_gray --processed data/processed_gray`.

## Schritt 5 – Baseline-CNN (Aufgabe 1.5)

```powershell
python scripts/train.py experiments/configs/cnn_baseline.yaml
```
Architektur (siehe `src/robotpose/models/cnn.py`):
```
Input 128×128×3 → Rescaling 1/255 → Augmentierung (nur Training)
→ [Conv 3×3 → BatchNorm → ReLU → MaxPool 2×2] × 3  (32, 64, 128 Filter)
→ Flatten → Dense 128 → BatchNorm → ReLU → Dropout 0.3 → Dense 5 (Softmax)
```
Ergebnis in `experiments/runs/<zeit>_cnn_baseline/`:
`curves.png` (Loss/Accuracy Training vs. Validierung), `confusion_matrix_val.png`, `_test.png`,
`classification_report_*.txt`, `metrics.json`, `model.keras`, `model_summary.txt` (Layer-Tabelle für die Ausarbeitung),
`fehlklassifikationen_val.png` (welche Bilder gehen schief – Gold für die Interpretation).

**Jetzt interpretieren, bevor man weiteroptimiert:**
- Schere zwischen Training und Validierung? → Overfitting → Regularisierung/Daten
- Beides niedrig? → Underfitting → Kapazität/Lernrate/Pipeline prüfen
- Welche Klassen werden verwechselt? Plausibel? (Ellbogen oben ↔ Handgelenk oben bei ähnlichem Blickwinkel?)
→ 3–5 Sätze in `experiments/EXPERIMENT_LOG.md`.

## Schritt 6 – Hyperparameter-Studie (Aufgabe 1.6)

Prinzip: **One-Factor-at-a-Time**, rundenweise, Gewinner übernehmen. Alles wird automatisch protokolliert –
auch Verschlechterungen (ausdrücklich gefordert).

```powershell
# Runde 1: Lernrate
python scripts/run_hparam_study.py experiments/configs/cnn_baseline.yaml --param training.learning_rate --values 0.01 0.001 0.0001
# Runde 2: Batchgröße (Basis-YAML vorher auf Gewinner-Lernrate setzen!)
python scripts/run_hparam_study.py experiments/configs/cnn_baseline.yaml --param training.batch_size --values 8 32 64
# Oder ganzer Studienplan:
python scripts/run_hparam_study.py experiments/configs/cnn_baseline.yaml --study experiments/configs/study_cnn_beispiel.yaml
```
Reihenfolge (Begründung in `docs/05`): Lernrate → Batchgröße → Architektur (Blöcke, Filter, Kernel, GAP) →
Aktivierung → Optimierer → Regularisierung (Dropout, Augmentierung, BatchNorm) → Loss → Epochen/Early Stopping.

Nach jeder Runde:
1. `experiments/runs/summary.csv` öffnen (Excel/pandas) – Spalten `val_acc`, `val_macro_f1`, `best_epoch`, `train_time_s`
2. Kurven der Runde nebeneinander legen (Notebook `12_…` oder Bildbetrachter)
3. Je Variante 1–3 Sätze in `EXPERIMENT_LOG.md` (Vorlage dort)
4. Gewinner in `cnn_baseline.yaml` eintragen (oder neue Datei `cnn_r2.yaml`), nächste Runde

Pflichtumfang laut Aufgabe (mind. je 2 Varianten): Epochen/Early Stopping · Batchgröße · Aktivierung · Lernrate ·
Optimierer · Loss · Schichten/Neuronen/Filtergrößen/Aufbau. Realistisch: 20–30 Läufe à wenige Minuten auf CPU.

**Testdaten:** werden bei jedem Lauf mit ausgewertet, aber **Entscheidungen nur nach Validierung** treffen. Die
Testzahl des finalen Modells ist die „ehrliche“ Zahl für die Ausarbeitung.

## Schritt 7 – Transfer Learning (Aufgabe 1.7)

```powershell
python scripts/train.py experiments/configs/tl_mobilenetv2.yaml                               # Phase 1: Basis eingefroren
python scripts/train.py experiments/configs/tl_mobilenetv2.yaml --set fine_tuning.enabled=true --name tl_mobilenetv2_ft
python scripts/train.py experiments/configs/tl_resnet50.yaml
python scripts/train.py experiments/configs/tl_efficientnetb0.yaml
# Varianten je Modell (Pflicht: Hyperparameter auch hier variieren)
python scripts/run_hparam_study.py experiments/configs/tl_mobilenetv2.yaml --param model.transfer.dropout --values 0.0 0.3 0.5
python scripts/run_hparam_study.py experiments/configs/tl_mobilenetv2.yaml --param fine_tuning.unfreeze_layers --values 10 30 60
```
Beim ersten Lauf werden die ImageNet-Gewichte heruntergeladen (Internet, 10–100 MB je Modell).
Fine-Tuning zeichnet in `curves.png` eine gestrichelte Linie an der Phasengrenze.

Vergleichstabelle für die Ausarbeitung: eigenes CNN vs. 3 TL-Modelle – Accuracy, Macro-F1 (Val + Test), Parameter,
Trainingszeit, Inferenzzeit/Bild (für die Demo). `python scripts/make_report_tables.py` erzeugt die Rohtabellen.

## Abschluss Teil 1

- Bestes Modell (nach Val-Macro-F1 **und** Demo-Tauglichkeit) nach `models/pose_final/` kopieren (Ordner des Laufs komplett).
- `EXPERIMENT_LOG.md` vollständig? Jede Zeile in `summary.csv` hat eine Interpretation?
- Abbildungen nach `report/figures/teil1/` kopieren, Dateinamen = Lauf-ID (Nachvollziehbarkeit).

## Häufige Fehler und Abhilfe

| Problem | Ursache | Lösung |
|---|---|---|
| `Keine Einträge in …train.csv` | Split nicht erzeugt / falscher Name | `make_split.py --name v1`, in YAML `data.split: v1` |
| `Bilder haben unterschiedliche Größen` | `data/processed` gemischt aus mehreren Läufen | `preprocess.py --overwrite` oder neues `--dst` |
| Training extrem langsam | 224 px + großes Netz auf CPU | 128 px, kleinere Blöcke; TL eingefroren ist schnell; Colab für TL |
| val_acc konstant 0.2 | siehe docs/05 2.4 (BatchNorm/Lernrate/Pipeline) | `fehlklassifikationen_val.png` ansehen; Labels prüfen |
| ImageNet-Download schlägt fehl | kein Internet / Proxy | einmal zuhause laufen lassen; Gewichte liegen danach in `~/.keras/models` |
