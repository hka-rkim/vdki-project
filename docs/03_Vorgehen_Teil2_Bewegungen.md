# 03 – Vorgehen Teil 2: Roboterbewegungen aus Videoschnipseln (eigene Verfahren)

Ziel: Aus einem kurzen Video einer Roboterbewegung die Klasse **PTP · gerade Linie (LIN) · zirkulär (CIRC) · sonstiges**
bestimmen – mit Verfahren aus der Vorlesung, **selbst implementiert** (`src/robotpose/motion/classifiers.py`).

```
Video ─> Tracking (TCP-Punkt je Frame) ─> Bahn (N×2) ─> 14 Merkmale ─> eigener Klassifikator ─> Klasse
            fremdes Verfahren erlaubt       CSV           features.py     kNN/Bayes/Baum/Perzeptron/MLP
```

Warum dieser Umweg über Merkmale? Ein Klassifikator braucht für jedes Beispiel gleich viele Zahlen. Videos sind
unterschiedlich lang, der Roboter steht an verschiedenen Stellen, die Bewegung ist mal groß, mal klein. Die Merkmale
sind **lage-, größen- und längenunabhängig** (z. B. „Luftlinie / Pfadlänge“) – deshalb reichen wenige Clips.

---

## Schritt 1 – Daten im Labor erheben (Aufgabe 2.1)

Siehe `docs/06_Datensammlung_Leitfaden.md`, Abschnitt Videos. Kurz:
- Kamera **fest** (Stativ), Roboter komplett im Bild, gleichbleibende Beleuchtung
- **Farbmarker** (z. B. grünes Klebeband/Kugel) am Flansch/Werkzeug → einfaches, robustes Tracking
- Je Klasse ≥ 25 Clips (besser 40), 2–6 s, Variation: Tempo (Override 10–100 %), Richtung, Größe der Bewegung, Lage im Arbeitsraum
  - **PTP**: Punkt-zu-Punkt (Gelenkraum-Interpolation → gekrümmte TCP-Bahn)
  - **LIN**: kartesisch gerade
  - **CIRC**: Kreisbogen (verschiedene Radien/Winkel, 60°–300°)
  - **sonstiges**: Stillstand, Stop-and-go, Zickzack (mehrere kurze PTPs), Handverfahren
- Dateinamen: `data/videos/<klasse>/<datum>_<nr>_<kurzinfo>.mp4` (z. B. `20261215_07_lin_schnell.mp4`)
- Protokoll `data/manifests/videos.csv`: Datei, Klasse, Programmzeile/Override, Kamera, Bemerkung

KRL-Beispielbewegungen (zum Programmieren am Roboter, Details in der KUKA-Anleitung im Materialordner):
```
PTP P1 Vel=50 % PDAT1          ; PTP
LIN P2 Vel=0.5 m/s CPDAT1      ; LIN
CIRC P3 P4 Vel=0.3 m/s CPDAT2  ; CIRC (Hilfspunkt P3, Zielpunkt P4)
```

## Schritt 2 – Tracking und Bahnen extrahieren (Aufgabe 2.2)

1. HSV-Farbbereich des Markers bestimmen:
   ```powershell
   python scripts/hsv_tuner.py --video data/videos/linear/20261215_07_lin_schnell.mp4
   ```
   Regler so einstellen, dass nur der Marker weiß erscheint; die Werte unten im Fenster notieren.
2. Alle Videos verarbeiten:
   ```powershell
   python scripts/extract_trajectories.py --tracker color --hsv-lower 40,80,80 --hsv-upper 85,255,255 --show
   ```
   Ergebnis: `data/trajectories/<klasse>/<clip>.csv` (frame, x, y) + fps.
   Alternativen: `--tracker csrt` (Box von Hand wählen), `--tracker motion` (Hintergrundsubtraktion).
3. Bahnen prüfen (`notebooks/20_Teil2_Bewegungen.ipynb` → `plot_trajectories`): Sieht eine LIN-Bahn gerade aus?
   Aussetzer? Falls ja: HSV-Bereich nachjustieren, Marker größer, Belichtung.

Für die Ausarbeitung (Pipeline zur Vorverarbeitung – Pflicht): Frame → HSV-Maske → Schwerpunkt → Bahn-Plot → Merkmalstabelle.
`ColorMarkerTracker.last_mask` liefert die Maske zum Abspeichern.

## Schritt 3 – Merkmale verstehen

`src/robotpose/motion/features.py` berechnet 14 Zahlen je Bahn (Tabelle mit Erwartung je Klasse in `docs/05` 3.4).
Vorgehen:
- Glätten (gleitender Mittelwert) gegen Tracking-Zittern
- Umparametrisieren auf 50 Punkte mit gleichem Abstand (Form) – zusätzlich Zeitreihe für Geschwindigkeit
- Geraden-Fit (PCA), Kreis-Fit (Kåsa), Richtungsänderungen, Krümmung, Geschwindigkeitsprofil

Im Notebook: Merkmalsverteilungen je Klasse plotten (Boxplots). Merkmale, die nichts trennen, benennen (und ggf. streichen) –
das ist ein bewertbares Ergebnis.

## Schritt 4 – Verfahren vergleichen, parametrieren, wählen (Aufgabe 2.3)

```powershell
python scripts/train_motion.py --compare                                   # alle Kandidaten, 5-fache Kreuzvalidierung
python scripts/train_motion.py --model knn --params k=5 weighted=true --notes "k=5 gewichtet"
python scripts/train_motion.py --model decision_tree --params max_depth=4
python scripts/train_motion.py --model mlp --params hidden=[16] lr=0.05 epochs=400
python scripts/train_motion.py --model perceptron --params lr=0.01 epochs=300
python scripts/train_motion.py --model naive_bayes
```
Jeder Lauf: `experiments/runs_motion/<zeit>_<modell>/` mit `metrics.json`, `confusion_matrix_cv.png`, `report.txt`,
`motion_model.pkl` (Skalierer + Modell + Klassen), bei Baum `baum_regeln.txt`, bei Perzeptron/MLP `konvergenz.png`;
Zeile in `experiments/runs_motion/summary.csv`.

Parameterstudien (Pflicht „parametriert“): z. B. k ∈ {1,3,5,7,9,11}, Tiefe ∈ {2,3,4,6,8}, Neuronen ∈ {4,8,16,32},
Lernrate ∈ {0.01, 0.05, 0.2}. Im Notebook als Kurve „Parameter → CV-Genauigkeit“ plotten.

Auswahlkriterien (Reihenfolge!): CV-Genauigkeit → Streuung → Einfachheit/Erklärbarkeit. Siehe `docs/05` 3.3.

**Warum Kreuzvalidierung statt Train/Test-Split?** Bei ~100–200 Clips wäre ein Testset von 20–30 Clips so klein,
dass eine einzige Fehlklassifikation die Accuracy um 3–5 % ändert. Kreuzvalidierung nutzt alle Daten zum Testen
(jeder Clip genau einmal) und liefert zusätzlich die Streuung.

## Schritt 5 – Interpretation (Pflicht)

Fragen, die die Ausarbeitung beantworten soll:
- Welche Klassen werden verwechselt? (Konfusionsmatrix) Physikalische Erklärung? (kurze PTP ≈ LIN; flacher CIRC-Bogen ≈ PTP)
- Welche Merkmale tragen am meisten? (Baumregeln; Merkmalsverteilungen)
- Wie robust gegen Kamerawinkel/Tempo? (Clips nach Tempo gruppieren, Genauigkeit vergleichen)
- Grenzen: Perspektive macht aus einem Kreis eine Ellipse → `circle_residual` steigt; Lösung: Kamera frontal zur Bewegungsebene

## Abschluss Teil 2

- Gewähltes Modell-Bundle nach `models/motion_final/motion_model.pkl` kopieren
- `summary.csv` + Konfusionsmatrizen + Parameterkurven → `report/figures/teil2/`
- Pipeline-Grafik (Mermaid unten als Vorlage) in die Ausarbeitung

```mermaid
flowchart LR
    V[Video-Clip] --> H[HSV-Schwellwert<br/>Marker-Maske]
    H --> C[Schwerpunkt je Frame]
    C --> T[Bahn N×2<br/>Lücken interpoliert]
    T --> S[Glätten + Umparametrisieren]
    S --> F[14 Merkmale<br/>straightness, circle_residual, ...]
    F --> Z[StandardScaler]
    Z --> K[Eigener Klassifikator<br/>kNN / Bayes / Baum / Perzeptron / MLP]
    K --> L[PTP · LIN · CIRC · sonstiges]
```
