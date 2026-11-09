# 06 – Leitfaden Datensammlung (Bilder für Teil 1, Videos für Teil 2)

Daten sind 20 % der Note und die Grundlage für alles andere. Schlechte Daten kann kein Modell retten.

---

## A. Bilder (Teil 1)

### A.1 Klassen – Labeling-Regel (vor dem Sammeln festlegen, mit Dozentin/Dozent abgleichen!)

Die vier Posen-Klassen beziehen sich auf die **Konfiguration eines 6-Achs-Knickarmroboters**
(vgl. KUKA „Status/Turn“ in der Formelsammlung im Materialordner):

| Klasse | Visuelle Regel (Vorschlag) | Typische Ansicht |
|---|---|---|
| **Ellbogen oben** | Das Ellbogengelenk (Achse A3) liegt **oberhalb** der gedachten Linie von Schulter (A2) zur Handwurzel (A5). Der Arm bildet ein „∧“. | Roboter von der Seite, Arm nach vorn/oben |
| **Ellbogen unten** | Ellbogengelenk liegt **unterhalb** dieser Linie („∨“), z. B. Arm weit nach vorn gestreckt mit hängendem Ellbogen oder Überkopf. | selten in Werbefotos → gezielt im Labor aufnehmen |
| **Handgelenk oben** | Die Handachse/Flansch (A5) ist relativ zum Unterarm **nach oben** geknickt (Werkzeug zeigt nach oben/schräg oben). | Nahaufnahme Unterarm + Hand |
| **Handgelenk unten** | Flansch relativ zum Unterarm **nach unten** geknickt (Werkzeug zeigt nach unten – häufigste Arbeitshaltung). | Nahaufnahme Unterarm + Hand |
| **Nichts davon** | Kein Roboter, anderer Robotertyp (SCARA, Delta, Cobot ohne klare Konfiguration), oder Roboter in gestreckter/neutraler Stellung ohne eindeutiges Merkmal. | gemischt |

**Einzel-Label-Regel:** Die ROI bestimmt die Klasse. Ein Foto kann also zwei Zuschnitte liefern:
ROI um die Ellbogen-Region → Ellbogen-Klasse; ROI um Unterarm + Hand → Handgelenk-Klasse.
So sind die Klassen eindeutig, und das Netz lernt lokale Merkmale.

Unbedingt: **3 Referenzbilder je Klasse** in `data/manifests/labeling_beispiele/` ablegen und im Team durchsprechen.

### A.2 Quellen

| Quelle | Hinweise | Kennzeichnung im Manifest |
|---|---|---|
| Eigene Fotos im Labor (KUKA) | Beste Qualität, alle Klassen gezielt einstellbar; verschiedene Winkel, Abstände, Beleuchtung; Smartphone reicht | `selbst` |
| ILIAS-Material | falls bereitgestellt | `ilias` |
| Hersteller-Websites / Datenblätter / Pressebilder (KUKA, ABB, FANUC, Yaskawa, Stäubli, Comau, Kawasaki, Universal Robots) | viele Posen, gute Qualität; Lizenz beachten (nur Lehre/Prüfung, nicht weiterverbreiten) | `www` + URL |
| Messe-/Produktvideos → Einzelframes | mit OpenCV Frames extrahieren (`cv2.VideoCapture`), viele Posen pro Video | `www` + URL |
| Wikimedia Commons, Flickr (CC-Lizenzen) | Lizenz dokumentieren | `www` + URL + Lizenz |
| Datensätze (Kaggle „industrial robot“, Roboflow Universe) | prüfen, ob 6-Achs-Roboter und Lizenz passend | `www` + URL |

Bildsuchen: „KUKA KR elbow“, „6-axis robot arm side view“, „Industrieroboter Pose“, „robot wrist down“, Hersteller + Modell.

**Rechtliches/Fairness:** Für die Prüfungsleistung ist die Nutzung zu Lehrzwecken üblich. Trotzdem: Quelle immer
dokumentieren, keine Bilder mit erkennbaren Personen, kein Weiterverteilen des Rohdatensatzes (deshalb `data/raw` nicht in Git).

### A.3 Umfang und Vielfalt

- Ziel ≥ 150 ROI-Zuschnitte je Klasse (≥ 300 ist deutlich besser für das eigene CNN)
- Vielfalt ist wichtiger als Masse: verschiedene Roboterfarben (orange, weiß, gelb, blau), Hintergründe (Labor, Halle, Studio),
  Blickwinkel (seitlich, schräg), Abstände, Beleuchtung
- Klassen **ausgewogen** halten (max. Verhältnis 2:1); „Ellbogen unten“ ist im Web selten → im Labor nachproduzieren
- Duplikate vermeiden (gleiches Bild in anderer Auflösung). Hash-Prüfung: `python -c "..."` oder einfach Dateigröße/Sichtprüfung

### A.4 Ablage und Manifest

```
data/raw/<quelle>/<name>.jpg               Original, unverändert
data/manifests/bilder_quellen.csv          datei, quelle(selbst|ilias|www), url, lizenz, datum, sammler, bemerkung
data/manifests/roi_manifest.csv            automatisch vom roi_tool: crop_path, source_path, label, x,y,w,h, labeler, timestamp
data/manifests/labeling_beispiele/         Referenzbilder je Klasse
```
Dateinamen: nur `a-z 0-9 _ -`, keine Leerzeichen/Umlaute (`web_kuka_0012.jpg`).
Die Manifeste sind **in Git**, die Bilder nicht (gemeinsamer Cloud-Ordner, Struktur identisch).

### A.5 Qualitätssicherung

1. Inter-Annotator-Check: 20 Bilder, alle labeln, Übereinstimmung ≥ 90 % → sonst Regel nachschärfen
2. Nach dem Split: `summary.json` prüfen – Klassen ausgewogen in allen drei Splits?
3. `notebooks/01_Daten_sichten.ipynb`: je Klasse 8 zufällige Zuschnitte ansehen – Fehler sofort korrigieren (Datei verschieben, Manifest anpassen)

---

## B. Videos (Teil 2)

### B.1 Aufbau im Labor
- Kamera auf Stativ, **frontal zur Hauptbewegungsebene** (Kreise sollen Kreise bleiben, keine Ellipsen), Roboter komplett im Bild
- Beleuchtung konstant, keine Fenster im Hintergrund (Flackern/Gegenlicht)
- **Farbmarker** am Flansch/Werkzeug: grünes oder pinkes Klebeband/Styroporkugel ∅ 3–5 cm; Farbe darf sonst nicht vorkommen (KUKA orange → nicht rot/orange nehmen)
- Auflösung 1080p, 30 fps reichen; Handykamera ok; Autofokus/Autobelichtung sperren, falls möglich

### B.2 Aufnahmeplan (Beispiel, je Klasse ≥ 25 Clips)

| Klasse | Variation | Clips |
|---|---|---|
| PTP | 10 verschiedene Punktpaare × Override 30/60/100 % | 30 |
| LIN | 5 Richtungen (horizontal, vertikal, diagonal, zur Kamera, von Kamera weg) × 3 Längen × 2 Tempi | 30 |
| CIRC | Radien 10/20/30 cm × Winkel 90/180/270° × 2 Tempi | 30 |
| sonstiges | Stillstand (5), Stop-and-go (8), Zickzack aus kurzen PTPs (8), Handverfahren/Jog (8) | ~30 |

Jeder Clip enthält **eine** Bewegung (Start kurz vor Beginn, Ende kurz nach Stillstand). Lange Aufnahmen später mit
einem Schnittprogramm oder OpenCV (Frame-Bereiche) zerteilen.

### B.3 Ablage
```
data/videos/<klasse>/<datum>_<nr>_<info>.mp4
data/manifests/videos.csv       datei, klasse, krl_befehl, override, kamera, datum, bemerkung
data/trajectories/<klasse>/…csv  (erzeugt, nicht von Hand)
```

### B.4 Sicherheit
KUKA-Arbeitsanweisung im Materialordner beachten; Einweisung durch Laborpersonal; Marker so anbringen, dass er keine
Kollision verursacht; Aufnahmen nur im T1-Betrieb/mit Freigabe, wie im Labor vorgeschrieben.

---

## C. Checkliste „Dateneigenschaften“ für die Ausarbeitung (direkt ausfüllbar)

- [ ] Ursprung je Quelle mit Anzahl (selbst / ilias / www)
- [ ] Bilddimensionen: Original-Spannweite (z. B. 640×480 bis 4032×3024), nach Vorverarbeitung 128×128×3
- [ ] Anzahl und Verteilung der Klassen (Tabelle aus `make_split.py`)
- [ ] Train/Val/Test: 70/15/15, gruppiert nach Quellbild (Begründung: Leakage)
- [ ] Beispielbilder je Klasse + Zwischenschritte der Vorverarbeitung + Augmentierungsraster
- [ ] Videos: Anzahl je Klasse, Dauer, fps, Auflösung, Aufbau (Skizze/Foto), Marker
