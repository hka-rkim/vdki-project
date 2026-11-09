# ROADMAP – von 0 Vorkenntnissen zur 1.0

Stand: 07.11.2026 · Abgabe: **07.02.2027, 23:55 Uhr** (ILIAS, ZIP) · Präsentation: **Mi 17.02.2027** (20 min + Live-Demo, alle)

Diese Roadmap verbindet zwei Dinge, die parallel laufen müssen: **Lernen** (Grundlagen verstehen) und
**Liefern** (Datensammlung, Modelle, Ausarbeitung). Das Lernen ist bewusst in die Arbeitsschritte eingebettet:
Man lernt das, was man für den nächsten Schritt braucht – nicht mehr, nicht weniger.

---

## 1. Was am Ende da sein muss (Rückwärtsplanung)

| Liefergegenstand | Bewertungsanteil | Wo entsteht es |
|---|---|---|
| Präsentation + Live-Demo (alle Verarbeitungsschritte zeigen) | 20 % | `report/presentation/`, `scripts/run_demo.py` |
| Bildverarbeitung / Daten (Herkunft, Verteilung, Split, ROI, Vorverarbeitung, Augmentierung, Beispielbilder) | 20 % | `data/`, `scripts/roi_tool.py`, `scripts/preprocess.py`, `scripts/make_split.py` |
| Teil 1: eigenes CNN + Hyperparameter-Historie + 3× Transfer Learning | 20 % | `experiments/runs/`, `EXPERIMENT_LOG.md` |
| Teil 2: Bewegungen mit eigenen Verfahren inkl. Vorverarbeitungs-Pipeline | 20 % | `experiments/runs_motion/`, `src/robotpose/motion/` |
| Teil 3: Integration (Ablaufgraph, farbige Rahmen, kurz erläutert) | 20 % | `src/robotpose/integration/`, `docs/04` |
| Ausarbeitung als PDF (Gliederung: siehe `docs/08`) | quer über alles | `report/` |
| ZIP: `Gruppen_Nr_Nachname1_Nachname2_Nachname3_Nachname4.zip` mit Code, Modellen, Datenverweis, PDF | Pflicht | Abgabe-Checkliste in `docs/08` |

**Faustregel für die 1.0:** Jeder der fünf Blöcke ist gleich viel wert. Ein perfektes CNN rettet keine schlampige
Datendokumentation. Lieber überall solide + sauber interpretiert als an einer Stelle brillant.

---

## 2. Phasenplan (13 Wochen)

Legende: 🎓 = Wissen, das in dieser Phase sitzen muss (Vorlesungskapitel; Einsteiger: persönlicher Lernpfad im Lernordner), 🔧 = Tun, 📄 = für die Ausarbeitung festhalten

### Phase 0 – Setup & Orientierung (Woche 1: 07.–15.11.)
- 🔧 Repository außerhalb OneDrive anlegen, venv, `pytest` grün, Smoke-Test mit synthetischen Daten (README-Schnellstart)
- 🔧 Git-Remote anlegen, alle 4 Mitglieder eingeladen, Branch-Regeln vereinbart (`docs/07`)
- 🔧 Rollen verteilen (Abschnitt 4), wöchentlichen Jour fixe festlegen
- 🔧 **Labor-Termine für Teil 2 anfragen** (KUKA-Roboter; Einweisung nötig – vgl. KUKA-Arbeitsanweisung im Ordner „Anleitung Materialien Kuka“)
- 🔧 **Offene Fragen an die Dozentin/den Dozenten klären** (Liste in `docs/01`, Abschnitt 5) – vor allem die Definition der Posen-Klassen
- 🎓 Grundbegriffe: Klassifikation, Train/Val/Test, Overfitting, Kennzahlen (Vorlesung Kap. 1–3)
- ✅ Meilenstein M0: Jeder kann das Repo klonen, Tests laufen, ein Smoke-Training starten.

### Phase 1 – Daten Teil 1 (Wochen 2–4: 16.11.–06.12.)
- 🔧 Bilder sammeln (Internet + eigene Fotos im Labor), je Klasse Ziel ≥ 150 Bilder, Quelle/Lizenz im Manifest (`docs/06`)
- 🔧 Labeling-Regeln mit Beispielbildern festlegen → alle labeln gleich (Inter-Annotator-Check: 20 Bilder von allen labeln, vergleichen)
- 🔧 ROI ausschneiden (`scripts/roi_tool.py`), Vorverarbeitung (`scripts/preprocess.py`), Split v1 (`scripts/make_split.py`)
- 📄 Dateneigenschaften-Tabelle (Ursprung, Dimensionen, Klassenverteilung, Split) – kommt automatisch aus `summary.json`
- 📄 Beispielbilder der Zwischenschritte (`preprocess_steps` + `utils/viz.show_preprocess_steps`)
- 🎓 Bilder als Zahlen, OpenCV-Vorverarbeitung, Faltung/Pooling, warum CNN, label-erhaltende Augmentierung (Kap. 10, ILIAS-Notebooks Cats & Dogs / Augmentation)
- ✅ Meilenstein M1: `data/splits/v1` existiert, `train.py cnn_baseline.yaml` läuft auf echten Daten durch.

### Phase 2 – Teil 1 Baseline & Hyperparameter (Wochen 5–7: 07.12.–27.12.)
- 🔧 Baseline trainieren, Kurven interpretieren (Over-/Underfitting?) → `EXPERIMENT_LOG.md`
- 🔧 Hyperparameter-Studie rundenweise (`run_hparam_study.py` + `study_*.yaml`): Lernrate → Batchgröße → Architektur → Aktivierung → Optimierer → Regularisierung → Loss. Gewinner jeder Runde in die Basis übernehmen.
- 📄 Für JEDEN Lauf: Kurven, Konfusionsmatrix, 1–3 Sätze Interpretation (besser/schlechter UND warum vermutlich)
- 🎓 Training verstehen: Loss, Gradientenabstieg, Lernrate, Optimierer, Regularisierung, Kurven lesen (Kap. 9–11)
- ✅ Meilenstein M2: bestes eigenes CNN gefunden, ≥ 15 protokollierte Läufe, Modelle gespeichert.

### Phase 3 – Daten & Verfahren Teil 2 (Wochen 5–8, parallel zu Phase 2: 07.12.–03.01.)
- 🔧 Labor: Videos aufnehmen (feste Kamera, Marker am Flansch, je Bewegungsart ≥ 25 Clips, Varianten in Tempo/Richtung/Größe) – `docs/06`
- 🔧 HSV-Bereich bestimmen (`hsv_tuner.py`), Bahnen extrahieren (`extract_trajectories.py`), Bahnen plotten und prüfen
- 🔧 Verfahren vergleichen (`train_motion.py --compare`), 2–3 Verfahren parametrieren (k, Tiefe, Neuronen, Lernrate), beste(s) wählen → `docs/05` Abschnitt 3
- 📄 Vorverarbeitungs-Pipeline als Grafik + Beispielbilder (Frame → Maske → Bahn → Merkmale), Kennzahlen/Konfusionsmatrizen je Verfahren
- 🎓 kNN, Bayes, Entscheidungsbaum, Perzeptron, Backpropagation, Kreuzvalidierung (Kap. 5–11) – die Implementierungen in `src/robotpose/motion/classifiers.py` erklären können
- ✅ Meilenstein M3: Bewegungsklassifikator mit dokumentierter Kreuzvalidierung, `motion_model.pkl` gespeichert.

### Phase 4 – Transfer Learning (Wochen 8–9: 28.12.–10.01.)
- 🔧 3 Basismodelle (MobileNetV2, ResNet50, EfficientNetB0) je: eingefroren → Fine-Tuning; je Modell 3–5 Varianten (Lernrate, Dropout, aufgetaute Schichten, Augmentierung)
- 📄 Vergleichstabelle eigenes CNN vs. 3 TL-Modelle: Accuracy, Macro-F1, Parameterzahl, Trainingszeit, Inferenzzeit → Interpretation (warum ist TL besser/schlechter?)
- 🎓 Transfer Learning: Feature Extraction vs. Fine-Tuning, Modellfamilien, preprocess_input (Keras-Guide „Transfer learning & fine-tuning“)
- ✅ Meilenstein M4: 3 TL-Modelle gespeichert und protokolliert.

### Phase 5 – Integration (Wochen 10–11: 11.01.–24.01.)
- 🔧 `run_demo.py` mit bestem Posen-Modell + Bewegungsmodell auf Labor-Videos und live mit Webcam testen
- 🔧 Robustheit: Glättung der Pose über Frames, Fenstergröße für Bewegung, Schwellwert „keine Bewegung“, Farben/Legende
- 📄 Ablaufgraph (Mermaid in `docs/04` → als Bild exportieren), Screenshots mit farbigen Rahmen, Kennzahlen auf Demo-Videos
- ✅ Meilenstein M5: Demo läuft stabil auf ≥ 3 Testvideos, Demo-Video aufgezeichnet (Fallback für die Präsentation!).

### Phase 6 – Ausarbeitung & Abgabe (Wochen 12–13: 25.01.–07.02.)
- 📄 Ausarbeitung nach Gliederung `docs/08` zusammenstellen; Tabellen aus `make_report_tables.py`; alle Abbildungen aus `experiments/`
- 🔧 Modelle nach `models/` kopieren, `data/README.md` (Datenverzeichnis-Struktur, Quellen) finalisieren, ZIP bauen, Checkliste abhaken
- 🔧 Präsentation entwerfen (20 min: ~12 Folien), Live-Demo proben, Rollen für die Präsentation
- ✅ Meilenstein M6: ZIP hochgeladen **mind. 1 Tag vor Frist**.

### Phase 7 – Präsentation (08.–17.02.)
- Probelauf vor Publikum (andere Gruppe), Fragen üben (Abschnitt 5), Demo auf dem Präsentationsrechner testen (Kamera, Pfade, venv!).

---

## 3. Zeitliche Puffer und Risiken

| Risiko | Gegenmaßnahme |
|---|---|
| Labor-Termine knapp (Weihnachten, Prüfungen) | **Jetzt** anfragen; Teil-2-Videos können auch mit Handy von jedem Roboterlauf gemacht werden |
| Zu wenige / zu ähnliche Bilder für Teil 1 | Früh anfangen, mehrere Quellen (Hersteller-Websites, Messevideos → Frames, eigene Fotos), Augmentierung |
| Klassendefinition unklar (Handgelenk/Ellbogen oben/unten) | Phase 0: Frage klären, Labeling-Regel mit Beispielbildern schriftlich festhalten |
| Training zu langsam auf Laptop-CPU | Bilder 128×128, kleine Netze zuerst; TL mit eingefrorener Basis ist schnell; ggf. Google Colab (GPU) für TL-Läufe |
| Notebook-Merge-Konflikte / Datenchaos | Git-Regeln `docs/07`, Daten nur im gemeinsamen Cloud-Ordner, Manifest-CSVs in Git |
| Live-Demo scheitert am Präsentationstag | Aufgezeichnetes Demo-Video als Fallback, Modelle + venv auf USB-Stick |

---

## 4. Rollen für 4 Personen (jeder versteht alles, einer verantwortet es)

| Rolle | Verantwortet | Hauptwerkzeuge |
|---|---|---|
| **A – Daten & Bildverarbeitung** | Bildsammlung, Labeling-Regeln, ROI, Vorverarbeitung, Augmentierung, Datenkapitel der Ausarbeitung | `roi_tool.py`, `preprocess.py`, `make_split.py`, `docs/06` |
| **B – Teil 1 Modelle** | eigenes CNN, Hyperparameter-Studie, Transfer Learning, `EXPERIMENT_LOG.md` | `train.py`, `run_hparam_study.py`, `experiments/configs` |
| **C – Teil 2 Bewegungen** | Labor-Aufnahmen, Tracking, Merkmale, eigene Klassifikatoren, Kreuzvalidierung | `hsv_tuner.py`, `extract_trajectories.py`, `train_motion.py` |
| **D – Integration & Abgabe** | Gesamtsystem, Demo, Ablaufgraph, Ausarbeitung zusammenführen, Präsentation koordinieren, ZIP | `run_demo.py`, `make_report_tables.py`, `report/` |

Regeln: Jede Pull-Request wird von einer anderen Rolle gereviewt (Wissenstransfer). Im Jour fixe erklärt jede Rolle in
5 Minuten, was sie getan hat und **warum** – das ist zugleich Präsentationstraining.

---

## 5. Definition of Done je Teil (Checkliste für die 1.0)

**Daten / Bildverarbeitung**
- [ ] Tabelle: Quelle (selbst/ilias/www), Anzahl je Klasse, Bilddimensionen, Train/Val/Test-Anteile
- [ ] Labeling-Regel schriftlich + je Klasse 3 Beispielbilder
- [ ] ROI-Verfahren beschrieben, Vorverarbeitungsschritte mit Beispielbildern (Original → Graustufen/CLAHE → Letterbox)
- [ ] Augmentierung: welche, warum label-erhaltend, Beispielraster

**Teil 1**
- [ ] Architektur-Skizze des eigenen CNN (Layer-Tabelle aus `model_summary.txt`)
- [ ] Baseline + Studie: je Parameter (Epochen/Early Stopping, Batchgröße, Aktivierung, Lernrate, Optimierer, Loss, Architektur) mind. 2 Varianten, jeweils Kurven + Konfusionsmatrix + Interpretation
- [ ] 3 TL-Modelle mit Hyperparameter-Varianten, Modelle gespeichert
- [ ] Vergleichstabelle und Fazit: welches Modell für die Demo und warum

**Teil 2**
- [ ] Datenerhebung beschrieben (Kamera, Marker, Bewegungen, Anzahl Clips je Klasse)
- [ ] Pipeline-Grafik: Video → Tracking → Bahn → Merkmale → Klassifikator
- [ ] Merkmale erklärt (Tabelle `FEATURE_NAMES` mit Bedeutung und Erwartung je Klasse)
- [ ] ≥ 3 eigene Verfahren verglichen (Kreuzvalidierung), Parameter variiert, Konfusionsmatrizen, Begründung der Wahl

**Teil 3**
- [ ] Ablaufgraph + Kurzbeschreibung, Screenshots mit farbigen Rahmen, Legende der Farben
- [ ] Laufzeit (FPS) und Grenzen (was geht schief, wann?) ehrlich beschrieben

**Allgemein**
- [ ] Jede Abbildung hat eine Bildunterschrift mit Aussage („Val-Loss steigt ab Epoche 12 → Overfitting, Early Stopping greift“)
- [ ] Code läuft aus dem ZIP heraus (README mit Installationsschritten), Modelle enthalten, Daten referenziert

---

## 6. Wöchentlicher Rhythmus (Vorschlag)

- **Mo:** Jour fixe 45 min – Stand je Rolle, Blocker, nächste Schritte, offene Fragen für die Dozentin/den Dozenten
- **unter der Woche:** Arbeit in Feature-Branches, kleine Pull-Requests, Review innerhalb 48 h
- **Fr:** 15 min „Experiment-Review“: `summary.csv` gemeinsam anschauen, `EXPERIMENT_LOG.md` ergänzen
- jederzeit: Fragen in `docs/01` Abschnitt 5 sammeln → gebündelt an die Dozentin/den Dozenten
