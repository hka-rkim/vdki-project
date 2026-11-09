# 08 – Ausarbeitung (PDF) und Präsentation

## 1. Gliederung der Ausarbeitung (deckt alle Pflichtpunkte der Aufgabe ab)

Die Nummern in Klammern verweisen auf die Pflichtliste der Aufgabe (`docs/01`, Abschnitt 7).

```
Deckblatt (1)                      Titel, Kurs RKIM WS26/27, Gruppennummer, Namen + Matrikelnummern, Datum
Inhaltsverzeichnis

1  Aufgabenstellung und Überblick            (½ Seite)  Ziel, drei Teile, Gesamtsystem in einem Bild
2  Daten und Bildverarbeitung                (2–3 Seiten)
   2.1 Datenerhebung Teil 1 (2): Ursprung (selbst/ilias/www mit Anzahl), Dimensionen, Klassenverteilung (Tabelle + Balkendiagramm), Labeling-Regel mit Beispielbildern
   2.2 ROI-Verfahren und Vorverarbeitung: Pipeline-Grafik, Beispielbilder der Zwischenschritte
   2.3 Train/Val/Test-Aufteilung (2): 70/15/15, gruppiert; Tabelle aus make_split.py
   2.4 Data Augmentation (3): welche, warum label-erhaltend, Beispielraster
   2.5 Datenerhebung Teil 2 (2/8): Laboraufbau (Foto/Skizze), Marker, Clips je Klasse, fps/Auflösung
3  Teil 1 – Eigenes CNN                        (4–6 Seiten)
   3.1 Netzarchitektur (4): Layer-Tabelle (model_summary.txt), Parameterzahl, Skizze
   3.2 Hyperparameter-Überblick (5): Tabelle Baseline-Werte + variierte Werte
   3.3 Baseline: Kurven, Konfusionsmatrix, Interpretation
   3.4 Optimierung (6) – je Parametergruppe ein Unterabschnitt mit Kurvenvergleich, Konfusionsmatrix des besten, Tabelle, Interpretation:
       Lernrate · Batchgröße · Architektur (Schichten/Neuronen/Filter) · Aktivierung · Optimierer · Regularisierung · Loss · Epochen/Early Stopping
   3.5 Finales eigenes CNN: Test-Kennzahlen, Fehlklassifikationen mit Erklärung
4  Teil 1 – Transfer Learning                  (3–4 Seiten)
   4.1 Vorgehen (eingefroren → Fine-Tuning), preprocess_input
   4.2 Modell 1/2/3 (7): je Kurven, Konfusionsmatrix, variierte Hyperparameter mit Kennzahlen
   4.3 Vergleich eigenes CNN vs. TL: Tabelle (Acc, Macro-F1, Parameter, Zeit), Interpretation
5  Teil 2 – Roboterbewegungen                   (3–4 Seiten) (8)
   5.1 Pipeline zur Vorverarbeitung: Grafik + Beispielbilder (Frame, Maske, Bahn)
   5.2 Merkmale: Tabelle mit Bedeutung und Erwartung je Klasse, Verteilungen (Boxplots)
   5.3 Eigene Verfahren: Kurzbeschreibung je Verfahren (Formel/Prinzip), Parameter
   5.4 Ergebnisse: Kreuzvalidierungs-Tabelle, Parameterkurven, Konfusionsmatrizen, Baumregeln, Konvergenzplots
   5.5 Wahl des Verfahrens und Interpretation (Verwechslungen physikalisch erklärt)
6  Teil 3 – Integration                         (1–2 Seiten) (9)
   6.1 Ablaufgraph (docs/04) + kurze Erläuterung
   6.2 Screenshots mit farbigen Rahmen, Farblegende, FPS, Grenzen
7  Fazit und Ausblick                           (½ Seite)
Anhang: Verzeichnisstruktur Daten/Code, Liste aller Läufe (tabellen_auto.md), Quellen
```

Umfang: 20–30 Seiten inkl. Abbildungen sind typisch. Lieber mehr Abbildungen mit kurzen, präzisen Unterschriften als lange Textblöcke.

## 2. Werkzeuge

- Tabellen: `python scripts/make_report_tables.py` → `report/tabellen_auto.md` (Markdown → in Word/LaTeX übernehmen)
- Abbildungen: aus `experiments/runs/<lauf>/*.png`, `experiments/runs_motion/<lauf>/*.png`, Notebooks mit `save_to=`
- Dateinamen in `report/figures/`: `teil1_lr_vergleich.png`, `teil1_cm_final_test.png`, … (Lauf-ID in der Bildunterschrift nennen)
- Schreibwerkzeug frei (Word, LaTeX/Overleaf, Markdown → Pandoc). Gemeinsames Dokument → am besten Overleaf oder Word-Online;
  Gliederung nach oben, jede Rolle schreibt ihren Teil, Rolle D führt zusammen.

## 3. So schreibt man eine Interpretation (Muster)

Schlecht: „Die Accuracy mit lr=0.01 war 0.71 und mit lr=0.001 0.86.“
Gut: „Mit lr = 0.01 oszilliert der Validierungs-Loss stark (Abb. 7, orange) und erreicht nur 0.71 Accuracy – die Schritte
sind zu groß, das Minimum wird überschossen. lr = 0.001 konvergiert glatt in 18 Epochen auf 0.86. Mit lr = 0.0001 steigt die
Accuracy nach 40 Epochen noch (0.78) – zu langsam für unser Budget. Wir übernehmen 0.001.“

Immer: **Beobachtung → Ursache (Hypothese) → Entscheidung.**

## 4. Abgabe-Checkliste (ZIP: `Gruppen_Nr_Nachname1_Nachname2_Nachname3_Nachname4.zip`)

- [ ] `Ausarbeitung.pdf` (Deckblatt mit Namen und Matrikelnummern)
- [ ] `code/` = Repo-Stand `main` (ohne `.git`, ohne venv, ohne `__pycache__`); README mit Installations- und Startanleitung
- [ ] `models/pose_final/` (model.keras, labels.json, preprocess.json), `models/transfer_*/`, `models/motion_final/motion_model.pkl`
- [ ] `experiments/runs/**` und `runs_motion/**` (Protokolle, Kurven, Konfusionsmatrizen) – Modelle darin optional
- [ ] `data/README.md` mit Datenverzeichnis-Struktur + Manifeste (`bilder_quellen.csv`, `roi_manifest.csv`, `videos.csv`) + Splits
- [ ] Datenverweis: Link zum Cloud-Ordner oder Beschreibung, falls Daten zu groß für ILIAS
- [ ] Test: ZIP auf einem anderen Rechner entpacken, `pip install -r requirements.txt`, `python scripts/run_demo.py …` läuft
- [ ] Upload mind. 24 h vor Frist (07.02., 23:55)

## 5. Präsentation (20 Minuten + Live-Demo, alle sprechen)

| Minute | Inhalt | Wer |
|---|---|---|
| 0–2 | Aufgabe, Gesamtsystem in einem Bild (Ablaufgraph) | D |
| 2–6 | Daten: Quellen, Labeling-Regel, ROI, Vorverarbeitung mit Zwischenbildern, Augmentierung, Split | A |
| 6–11 | Teil 1: Architektur, 2–3 lehrreiche Hyperparameter-Vergleiche (Kurven!), Transfer Learning Vergleichstabelle | B |
| 11–15 | Teil 2: Pipeline, Merkmale, Verfahrensvergleich, Baumregeln als Erklärung, Konfusionsmatrix | C |
| 15–18 | **Live-Demo** (Webcam/Video) + Fallback-Video | D (+alle) |
| 18–20 | Grenzen, was wir gelernt haben, Ausblick | alle |

Tipps:
- Jede Folie eine Aussage im Titel („Lernrate 1e-3 konvergiert am stabilsten“), nicht „Ergebnisse“.
- **Alle Verarbeitungsschritte zeigen** (Vorgabe!): Originalbild → ROI → vorverarbeitet → Vorhersage; Frame → Maske → Bahn → Merkmale → Klasse.
- Demo-Risiko minimieren: Modelle lokal, venv getestet, Kamera vorher ausprobiert, aufgezeichnetes Video als Plan B.
- Fragen antizipieren: Warum CNN? Warum kein YOLO zur Klassifikation? Wie funktioniert Backprop in eurem MLP? Warum Kreuzvalidierung? Was ist Data Leakage? Warum kein vertikales Spiegeln? Warum gruppierter Split? Was macht BatchNorm? (Antworten müssen alle vier geben können.)
- Probelauf mit Stoppuhr, mindestens zweimal.
