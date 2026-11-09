# 04 – Vorgehen Teil 3: Integration – Posen und Bewegungen in einem Programm

Ziel: Ein Programm, das in einem Video/Kamerabild **gleichzeitig** die statische Pose (Teil 1, CNN) und die
Bewegungsart (Teil 2, eigenes Verfahren) erkennt und beides mit **unterschiedlich farbigen Rahmen** markiert.
Umsetzung: `src/robotpose/integration/pipeline.py`, Start über `scripts/run_demo.py`.

## Ablaufgraph (für die Ausarbeitung – „Grafik: Aufbau Verfahren“)

```mermaid
flowchart TD
    A[Kamera / Videodatei] --> B[Frame]
    B --> C{Roboter-ROI}
    C -->|feste Box oder Tracker| D[ROI-Ausschnitt]
    D --> E[preprocess_image<br/>identisch zum Training]
    E --> F[Pose-CNN<br/>alle n Frames]
    F --> G[Glättung über 5 Vorhersagen]
    G --> H[Pose + Wahrscheinlichkeit]

    B --> I[TCP-Tracker<br/>Farbmarker / CSRT]
    I --> J[Punkt x,y]
    J --> K[Gleitendes Fenster<br/>letzte 2 s]
    K --> L{Pfadlänge > Schwelle?}
    L -->|nein| M[Bewegung: sonstiges / Stillstand]
    L -->|ja| N[trajectory_features]
    N --> O[Eigener Klassifikator<br/>motion_model.pkl]
    O --> P[Bewegung + Wahrscheinlichkeit]

    H --> Q[Anzeige]
    M --> Q
    P --> Q
    Q --> R[Rahmen um ROI in Posen-Farbe<br/>Bahn + Rahmen in Bewegungs-Farbe<br/>Textzeile]
```

Farben (BGR in `config.py`): Posen grün/orange/blau/magenta/grau · Bewegungen gelb/cyan/rot/weiß. Legende in die Ausarbeitung.

## Schritt 1 – Modelle bereitstellen

- Posen: Run-Ordner des besten Teil-1-Modells (`model.keras`, `labels.json`, `preprocess.json`) → z. B. `models/pose_final/`
- Bewegung: `motion_model.pkl` des besten Teil-2-Laufs → `models/motion_final/`

## Schritt 2 – Demo starten

```powershell
# Videodatei, feste ROI (x,y,w,h in Pixeln), Farbmarker-Tracking
python scripts/run_demo.py --pose-run models/pose_final --motion-model models/motion_final/motion_model.pkl ^
    --video data/videos/demo/demo01.mp4 --roi 320,80,640,720 --tracker color --hsv-lower 40,80,80 --hsv-upper 85,255,255

# Webcam, Greifer-Box per Hand wählen (CSRT-Tracker)
python scripts/run_demo.py --pose-run models/pose_final --motion-model models/motion_final/motion_model.pkl --camera 0 --tracker csrt

# Annotiertes Video für Präsentation/Ausarbeitung schreiben
python scripts/run_demo.py ... --video clip.mp4 --out report/figures/teil3/demo_annotiert.mp4 --no-show
```

## Schritt 3 – Robustheit einstellen (und dokumentieren)

| Stellschraube | Parameter | Wirkung |
|---|---|---|
| CNN-Frequenz | `--pose-every 3` | CNN nur jeden 3. Frame → höhere FPS |
| Glättung Pose | `PoseRecognizer(smooth_n=5)` | Mittel der letzten 5 Vorhersagen gegen Flackern |
| Bewegungsfenster | `--window 2.0` | kürzer = reagiert schneller, aber kurze Bögen sehen gerade aus |
| Stillstand-Schwelle | `IntegratedRecognizer(min_path_px=15)` | darunter „sonstiges“ ohne Klassifikator |
| ROI | `--roi` oder Tracker | feste Kamera → feste Box ist am stabilsten |

Messen und in die Ausarbeitung: FPS (Frames/s) mit/ohne CNN, Latenz bis zur ersten Bewegungs-Erkennung (= Fensterlänge),
Erkennungsrate auf 3–5 Demo-Videos (Pose je Frame-Mehrheit, Bewegung je Clip).

## Schritt 4 – Fehlerfälle provozieren (das ist Teil der Bewertung „kurz erläutern“)

- Marker verdeckt → Tracker verliert → Lücken interpoliert; bei langer Lücke Fenster leeren (`reset()`)
- Bewegung quer zur Kamera vs. auf die Kamera zu → Bahn verkürzt sich perspektivisch → mehr „sonstiges“
- Pose während der Bewegung wechselt → Glättung verzögert ~5 Frames
- Fremde Objekte in Marker-Farbe → HSV-Bereich enger, `min_area` höher

## Schritt 5 – Erläuterung (Vorlage für die Ausarbeitung, ~1/2 Seite)

> Das Gesamtsystem verarbeitet jedes Kamerabild in zwei parallelen Zweigen. Im **Posenzweig** wird eine feste
> Roboter-ROI ausgeschnitten, mit der im Training verwendeten Vorverarbeitung (Letterbox 128×128, …) aufbereitet und
> alle drei Frames vom CNN klassifiziert; die letzten fünf Wahrscheinlichkeitsvektoren werden gemittelt. Im
> **Bewegungszweig** liefert ein Farbmarker-Tracker die Position des Werkzeugpunkts; aus einem gleitenden Fenster von
> zwei Sekunden werden 14 formbeschreibende Merkmale berechnet und mit dem in Teil 2 gewählten Verfahren (kNN, k = 5)
> klassifiziert. Beide Ergebnisse werden als farbige Rahmen (Pose um die ROI, Bewegung um die Bahn) mit Beschriftung
> eingeblendet. Das System erreicht auf einem Laptop (CPU) ca. X FPS.
