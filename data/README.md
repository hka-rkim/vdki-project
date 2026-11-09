# data/ – Datenverzeichnis

Die Daten selbst sind **nicht** in Git (zu groß, Lizenz). Sie liegen im gemeinsamen Cloud-Ordner mit exakt dieser
Struktur und werden hierher kopiert (oder `ROBOTPOSE_DATA_DIR` zeigt dorthin). In Git sind nur Manifeste und Splits.

```
data/
├── raw/<quelle>/*.jpg            Original-Bilder, unverändert          (Cloud)
├── roi/<klasse>/<quelle>__<n>.jpg Zuschnitte aus roi_tool.py          (Cloud)
├── processed/<klasse>/*.png      vorverarbeitet, feste Größe           (Cloud / lokal erzeugbar)
│   └── preprocess_config.json    verwendete Parameter
├── splits/<name>/                train.csv, val.csv, test.csv, summary.json, preprocess_config.json   (GIT)
├── manifests/                    bilder_quellen.csv, roi_manifest.csv, videos.csv, labeling_beispiele/  (GIT)
├── videos/<klasse>/*.mp4         Videoschnipsel Teil 2                 (Cloud)
├── trajectories/<klasse>/*.csv   extrahierte Bahnen                    (Cloud / lokal erzeugbar)
└── synthetic/                    künstliche Testdaten (make_synthetic_data.py), jederzeit neu erzeugbar
```

Klassen (Ordnernamen exakt so, siehe `src/robotpose/config.py`):
- Posen: `handgelenk_oben`, `handgelenk_unten`, `ellbogen_oben`, `ellbogen_unten`, `nichts_davon`
- Bewegungen: `ptp`, `linear`, `zirkular`, `sonstiges`

## Datenquellen (für die Ausarbeitung hier pflegen)

| Quelle | Typ | Anzahl Bilder/Clips | Lizenz/Hinweis |
|---|---|---|---|
| Labor HKA, KUKA … | selbst | – | – |
| … | www | – | URL siehe manifests/bilder_quellen.csv |

## Cloud-Ordner
Link: (hier eintragen) – Struktur identisch zu oben. Nach dem Hochladen neuer ROI-Zuschnitte: `roi_manifest.csv` committen.
