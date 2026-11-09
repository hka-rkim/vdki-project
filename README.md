# rkim-roboterposen

**Prüfungsleistung RKIM WS 26/27 – Erkennung von Roboterposen (Bilder, CNN) und Roboterbewegungen (Videos, eigene Verfahren) an 6-Achs-Industrierobotern.**

Dieses Repository ist so aufgebaut, dass ein Team die Aufgabe Schritt für Schritt bearbeiten kann und jede
Entscheidung begründen kann. Anleitungen stehen in `docs/`, Werkzeuge in `scripts/`, der wiederverwendbare Code in `src/robotpose/`.

> **Neu hier? Lies in dieser Reihenfolge:**
> 1. [ROADMAP.md](ROADMAP.md) – Plan von heute bis zur Abgabe (Phasen, Meilensteine, Rollen)
> 2. [docs/01_Aufgabenstellung_Analyse.md](docs/01_Aufgabenstellung_Analyse.md) – was genau wird bewertet?
> 3. [docs/05_Entscheidungshilfen.md](docs/05_Entscheidungshilfen.md) – welches Verfahren, welcher Wert, warum
> 4. Dann die Vorgehens-Anleitungen `docs/02…04` zu den drei Aufgabenteilen.
>
> Grundlagen (Lernpfad für Einsteiger, Glossar, kommentierter Beispiel-Durchlauf) liegen bewusst **nicht** im Repo,
> sondern im persönlichen Lernordner `Lernen_und_Erklaerungen/` neben diesem Projekt. Bei Bedarf kann das Team sie unter `docs/lernen/` aufnehmen.

---

## Schnellstart (10 Minuten)

```powershell
# 1) Repository an einen Ort AUSSERHALB von OneDrive legen (z. B. C:\dev\rkim-roboterposen) – siehe docs/07
cd C:\dev\rkim-roboterposen

# 2) Eigene virtuelle Umgebung anlegen und Pakete installieren (einmalig, dauert einige Minuten)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .                      # macht "import robotpose" überall möglich

# 3) Funktionstest OHNE echte Daten: künstliche Bilder/Bahnen erzeugen, Pipeline komplett durchlaufen
python -m pytest                      # alle Tests müssen grün sein
python scripts/make_synthetic_data.py
python scripts/train.py experiments/configs/synthetic_smoke.yaml
python scripts/train_motion.py --data data/synthetic/trajectories --compare
```

Wenn das läuft, funktioniert deine Umgebung. Ab jetzt geht es mit echten Daten weiter (siehe Roadmap, Phase 1).
Die Artefakte des Funktionstests (`data/synthetic/`, `data/splits/synthetic/`, `experiments/runs*/*synthetic*`) sind
per `.gitignore` ausgeschlossen und können jederzeit gelöscht und neu erzeugt werden.

> Falls `Activate.ps1` wegen der Ausführungsrichtlinie blockiert wird:
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` einmalig ausführen.
>
> **Python-Version:** Getestet mit 3.14 (TensorFlow dort nur als Vorabversion 2.22rc). Empfohlen für das Team: **Python 3.11 oder 3.12**
> (stabile TensorFlow-Pakete). Wichtig ist vor allem, dass **alle dieselbe Version** nutzen (`python --version`).

---

## Ordnerstruktur

```
rkim-roboterposen/
├── README.md                 <- du bist hier
├── ROADMAP.md                <- Projektplan, Meilensteine, Rollen, Definition of Done
├── requirements.txt          <- Python-Abhängigkeiten
├── pyproject.toml            <- macht src/robotpose zu einem installierbaren Paket
├── .gitignore / .gitattributes
│
├── docs/                     <- Anleitungen (Lesereihenfolge: Nummern)
│   ├── 01_Aufgabenstellung_Analyse.md   <- Anforderungen, Bewertung, offene Fragen an die Dozentin/den Dozenten
│   ├── 02_Vorgehen_Teil1_Posen_CNN.md
│   ├── 03_Vorgehen_Teil2_Bewegungen.md
│   ├── 04_Vorgehen_Teil3_Integration.md
│   ├── 05_Entscheidungshilfen.md        <- WELCHES Verfahren / WELCHER Hyperparameter und WARUM
│   ├── 06_Datensammlung_Leitfaden.md
│   ├── 07_Git_Anleitung_Team.md
│   └── 08_Ausarbeitung_und_Praesentation.md
│
├── src/robotpose/            <- wiederverwendbarer Code (Paket)
│   ├── config.py             <- Klassen, Farben, Pfade – EINMAL definiert
│   ├── data/                 <- ROI-Tool, Vorverarbeitung, Augmentierung, Split, Laden
│   ├── models/               <- eigenes CNN (cnn.py), Transfer Learning (transfer.py)
│   ├── training/             <- Trainingslauf, Experiment-Protokoll, Auswertung
│   ├── motion/               <- Teil 2: Tracking, Bahn-Merkmale, EIGENE Klassifikatoren (numpy)
│   ├── integration/          <- Teil 3: Gesamtsystem mit farbigen Rahmen
│   ├── synthetic.py          <- künstliche Testdaten
│   └── utils/viz.py          <- Plots für Notebooks/Ausarbeitung
│
├── scripts/                  <- Kommandozeilen-Werkzeuge (je ein Arbeitsschritt)
│   ├── roi_tool.py               Schritt 1.3  Roboter ausschneiden + labeln
│   ├── preprocess.py             Schritt 1.4  Vorverarbeitung (OpenCV)
│   ├── make_split.py             Train/Val/Test-Aufteilung
│   ├── train.py                  Schritt 1.5/1.7  CNN oder Transfer Learning trainieren
│   ├── run_hparam_study.py       Schritt 1.6  Hyperparameter-Studie (alles protokolliert)
│   ├── hsv_tuner.py              Teil 2  Farbbereich für Marker-Tracking finden
│   ├── extract_trajectories.py   Teil 2  Bahnen aus Videos
│   ├── train_motion.py           Teil 2  eigene Klassifikatoren trainieren/vergleichen
│   ├── run_demo.py               Teil 3  Live-Demo
│   ├── make_synthetic_data.py    Testdaten
│   └── make_report_tables.py     Tabellen für die Ausarbeitung
│
├── experiments/
│   ├── configs/              <- YAML-Konfigurationen (Baseline, TL-Modelle, Studienplan)
│   ├── runs/                 <- entsteht beim Training: ein Ordner pro Lauf + summary.csv (Teil 1)
│   ├── runs_motion/          <- dito für Teil 2
│   └── EXPERIMENT_LOG.md     <- handschriftliche Interpretation jedes Laufs (Pflicht!)
│
├── data/                     <- Daten (NICHT in Git, siehe data/README.md)
│   ├── raw/  roi/  processed/  splits/  manifests/  videos/  trajectories/  (synthetic/ beim Funktionstest)
├── models/                   <- finale Modelle für die Abgabe (nicht in Git)
├── notebooks/                <- Arbeits-Notebooks: Daten sichten, Läufe vergleichen, Teil 2 erkunden, Demo
├── report/                   <- Ausarbeitung, Abbildungen, Präsentation
└── tests/                    <- automatische Tests (python -m pytest)
```

## Die drei Aufgabenteile in einem Satz

| Teil | Aufgabe | Unser Weg | Doku |
|---|---|---|---|
| 1 | 5 statische Posen aus Bildern erkennen | Bilder sammeln → ROI → OpenCV-Vorverarbeitung → eigenes CNN → Hyperparameter-Studie → 3× Transfer Learning | [docs/02](docs/02_Vorgehen_Teil1_Posen_CNN.md) |
| 2 | Bewegungsart aus Videoschnipseln (PTP, LIN, CIRC, sonstiges) | Labor-Videos → TCP-Tracking → Bahn-Merkmale → **eigene** Verfahren aus der Vorlesung (kNN, Bayes, Baum, Perzeptron, MLP) | [docs/03](docs/03_Vorgehen_Teil2_Bewegungen.md) |
| 3 | Beides in einem Programm, farbige Rahmen | `IntegratedRecognizer`: CNN auf ROI + Tracker-Fenster → Klassifikator → Anzeige | [docs/04](docs/04_Vorgehen_Teil3_Integration.md) |

## Grundprinzipien dieses Projekts

1. **Alles wird protokolliert.** Jeder Trainingslauf schreibt Konfiguration, Kurven, Konfusionsmatrix und Modell
   in einen eigenen Ordner und eine Zeile in `summary.csv`. Die Aufgabe verlangt genau das – und es erspart die
   Nacharbeit vor der Abgabe.
2. **Ein Parameter nach dem anderen.** Nur so kann man Ursache und Wirkung zuordnen (Hyperparameter-Studie).
3. **Vorverarbeitung ist Teil des Modells.** Dieselbe Funktion `preprocess_image` läuft im Training und live.
4. **Eigene Klassifikation, fremde Hilfsmittel.** OpenCV/Tracker/YOLO dürfen Bilder vorbereiten und Objekte finden –
   klassifizieren müssen unsere Netze und unsere numpy-Verfahren.
5. **Erst verstehen, dann optimieren.** Jede Zahl in der Ausarbeitung bekommt einen Satz Interpretation.

## Hilfe

- "Welches Verfahren / welcher Wert?" → [docs/05_Entscheidungshilfen.md](docs/05_Entscheidungshilfen.md)
- Fehler beim Training (NaN, stagniert, Overfitting)? → Tabelle "Symptom → Maßnahme" in docs/05
- Git-Konflikt im Notebook? → [docs/07_Git_Anleitung_Team.md](docs/07_Git_Anleitung_Team.md)
- Was muss in die Ausarbeitung / das ZIP? → [docs/08_Ausarbeitung_und_Praesentation.md](docs/08_Ausarbeitung_und_Praesentation.md)
- Begriffe und Grundlagen → Glossar und Lernpfad im Lernordner `Lernen_und_Erklaerungen/` (außerhalb des Repos)
