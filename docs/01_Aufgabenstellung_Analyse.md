# 01 – Aufgabenstellung analysiert: Was wird wirklich verlangt und bewertet?

Quelle: `Projektarbeit/Aufgabe_RKIM_WS2627.pdf` (3 Seiten). Hier zerlegt in prüfbare Anforderungen.

## 1. Rahmenbedingungen

| Punkt | Vorgabe | Konsequenz für uns |
|---|---|---|
| Team | 4 Personen, Eintrag in ILIAS | Rollen in ROADMAP Abschnitt 4 |
| Sprache/Tools | Python; ChatGPT o. ä. erlaubt | Alles in Python, Code trotzdem selbst verstehen (Fragen in der Präsentation!) |
| Vorverarbeitung | OpenCV „oder ähnliches“ mit **allen** Funktionen erlaubt | Wir nutzen OpenCV für ROI, Resize, Graustufen, CLAHE, Tracking |
| Fremde Tools | erlaubt zum Finden von ROIs / Tracking, **NICHT zur Klassifikation** | YOLO o. ä. nur als Detektor denkbar; kein fertiges Klassifikationsnetz |
| Transfer Learning | erlaubt in Aufgabe 1.7 (nicht YOLO) | 3 vortrainierte Basisnetze mit eigenem Kopf |

## 2. Teil 1 – Statische Roboterposen (Bilder)

Klassen (5, laut Aufgabe): **Handgelenk oben · Handgelenk unten · Ellbogen oben · Ellbogen unten · Nichts davon**

Pflichtschritte:
1. **Bilder sammeln** (Internet / selbst) „verschiedenster Roboterposen von 6-Achs-Industrierobotern“
2. **ROI ausschneiden** mit Verfahren der Wahl
3. **Vorverarbeiten** mit OpenCV o. ä.
4. **Eigenes CNN ohne Transfer Learning** (kein YOLO, kein fertiges Verfahren)
5. **Optimieren mit Historie** – explizit gefordert:
   - Anzahl Epochen bzw. Early Stopping
   - Batchgröße
   - Aktivierungsfunktion
   - Lernrate
   - Optimierer
   - Lossfunktion
   - Anzahl Schichten / Neuronen / Filtergrößen / Aufbau
   - Ergebnisse **beschreiben und INTERPRETIEREN**
   - **Für jeden geänderten Parameter**: Loss-/Konvergenzkurven inkl. Validierung + Accuracy protokollieren – **auch Verschlechterungen**
   - Modelle speichern, Konfusionsmatrizen angeben
6. **Transfer Learning**: 3 verschiedene Modelle, je Kenndaten protokollieren, Modelle speichern, kurz beschreiben **und** interpretieren

→ In unserem Repo: `scripts/train.py` + `scripts/run_hparam_study.py` erzeugen die Historie automatisch
(`experiments/runs/<lauf>/` + `summary.csv`). Die Interpretation schreiben wir in `experiments/EXPERIMENT_LOG.md`.

## 3. Teil 2 – Einfache Roboterbewegungen (Videoschnipsel)

Klassen: **PTP · gerade Linie (LIN) · zirkulär (CIRC) · sonstiges**

1. **Daten im Labor erheben** (Roboter am Standort)
2. ggf. vorverarbeiten
3. **Eigene Verfahren** anwenden – „aus Vorlesung, selbst zusammengebaut und parametriert“

→ Das heißt: **kein** scikit-learn-Klassifikator, **kein** fertiges Netz. Unsere Implementierungen in
`src/robotpose/motion/classifiers.py` (kNN, Naive Bayes, Entscheidungsbaum, Perzeptron, MLP mit Backpropagation)
sind exakt die Vorlesungskapitel 6–11. Tracking (Bahn des Werkzeugs) darf mit fremden Verfahren erfolgen.

## 4. Teil 3 – Integration

- Ein Programm erkennt **sowohl** statische Posen **als auch** Bewegungen
- Klassifikation mit **unseren** Verfahren; Tracking etc. fremd erlaubt
- Gefundene Posen und Bewegungen mit **unterschiedlich farbigen Rahmen** markieren

→ `src/robotpose/integration/pipeline.py`, Demo über `scripts/run_demo.py`.

## 5. Offene Fragen – vor Phase 1 klären (Dozentin/Dozent, ILIAS-Forum)

Diese Punkte sind in der Aufgabe nicht eindeutig; eine kurze Rückfrage spart Wochen:

1. **Klassendefinition Posen:** Ein realer Roboter hat *gleichzeitig* einen Ellbogen- und einen Handgelenk-Zustand.
   Ist ein Bild genau **einer** Klasse zuzuordnen (Single-Label, wie die 5er-Liste nahelegt) – und falls ja, nach welcher
   Regel (dominantes/offensichtliches Merkmal? Bildausschnitt nur Ellbogen bzw. nur Handgelenk?) – oder sind
   mehrere Labels pro Bild möglich (Multi-Label)?
   *Unser Vorschlag, falls keine Antwort:* Single-Label; die ROI wird so gewählt, dass **ein** Merkmal im Mittelpunkt steht
   (ROI um Ellbogen-Region → Ellbogen-Klasse, ROI um Handgelenk-Region → Handgelenk-Klasse, Gesamtroboter in neutraler
   Stellung oder Nicht-Roboter → „Nichts davon“). Regel schriftlich festhalten (`docs/06`).
2. **Was bedeutet „oben/unten“ genau?** KUKA-Status-Bits (Ellbogen: Lage von A3 relativ zur Verbindungslinie Schulter–Handwurzel;
   Handgelenk: Vorzeichen von A5) oder rein visuell (Hand zeigt nach oben/unten)? Vorschlag: visuelle Regel + Verweis auf
   Formelsammlung KUKA.
3. **„Nichts davon“:** Nur andere Roboterposen oder auch Nicht-Roboter-Bilder? (Wir nehmen beides auf, getrennt gekennzeichnet.)
4. **Datenmenge:** Gibt es eine Mindestanzahl Bilder je Klasse? (Wir planen ≥ 150.)
5. **Teil 2 Videos:** Reicht Handykamera? Darf ein Farbmarker am Flansch angebracht werden?
6. **Abgabeformat Modelle:** `.keras` ok? Größenlimit im ILIAS-Upload?
7. **Präsentationsrechner:** eigener Laptop + Webcam erlaubt?

## 6. Bewertungslogik → Prioritäten

```
Präsentation 20 % | Daten/Bildverarbeitung 20 % | Teil 1 20 % | Teil 2 20 % | Teil 3 20 %
```

- **Daten (20 %)** werden oft unterschätzt: Herkunft, Verteilung, Split, Augmentierung, Zwischenbilder sauber dokumentieren.
- **Teil 1 (20 %)**: Vollständigkeit der Historie zählt mehr als die letzte Nachkommastelle Accuracy.
- **Teil 2 (20 %)**: „eigene Verfahren“ – Implementierung erklären können (in der Präsentation wird gefragt!).
- **Teil 3 (20 %)**: funktionierende Demo + verständlicher Ablaufgraph.
- **Präsentation (20 %)**: alle reden, alle Schritte zeigen, Live-Demo. Üben!

## 7. Was in die Ausarbeitung (PDF) muss – Pflichtliste aus der Aufgabe

1. Deckblatt: Namen, Matrikelnummern
2. Dateneigenschaften (Teil 1 und 2): Ursprung (selbst/ilias/www), Dimensionen, Anzahl & Verteilung der Klassen, Aufteilung Train/Val/Test
3. Verwendete Data Augmentation (eigene oder im CNN)
4. Netzarchitekturen
5. Überblick der verwendeten und veränderten Hyperparameter
6. Alle optimierten Hyperparameter mit Ergebnissen (Kennzahlen, Konfusionsmatrix, Konvergenz-/Lossfunktion)
7. Die 3 Transfer-Learning-Netze mit veränderten Hyperparametern und Kennzahlen
8. Teil 2 analog zu Teil 1 inkl. Pipeline zur Vorverarbeitung
9. Teil 3: Grafik Aufbau (Ablaufgraph) + kurze Erläuterung
   - Beispielbilder für Zwischenschritte der Bildverarbeitung/Merkmalserkennung
   - Kennzahlen und Kurven

Vollständige Gliederung mit Vorlage: `docs/08_Ausarbeitung_und_Praesentation.md`.
