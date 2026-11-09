# 05 – Entscheidungshilfen: Welches Verfahren, welcher Wert – und warum?

Dieses Dokument beantwortet die Frage „Woher weiß ich, was ich nehmen soll?“ für jede Entscheidung im Projekt.
Jede Entscheidung folgt demselben Muster: **Frage → Kriterien → Optionen → Empfehlung → Wie begründe ich es in der Ausarbeitung.**

---

## 1. Grundsatzentscheidung: Welche Art von Lernen?

| Frage | Antwort | Begründung |
|---|---|---|
| Haben wir Labels? | Ja (Posen-Klassen, Bewegungsklassen) | → **überwachtes Lernen** |
| Ist Clustering (k-Means etc.) sinnvoll? | **Nein** als Klassifikator | Clustering findet Gruppen *ohne* Labels; es garantiert nicht, dass die Gruppen unseren Klassen entsprechen. Erlaubter Nebeneinsatz: Daten erkunden (Duplikate, Ausreißer finden). |
| Klassifikation oder Regression? | Klassifikation | Zielgröße ist eine Kategorie, keine Zahl. |
| Single- oder Multi-Label (Teil 1)? | Single-Label (5 Klassen, Softmax) – sofern die Dozentin/der Dozent nichts anderes sagt | Aufgabe listet 5 Klassen inkl. „Nichts davon“ → klassische Mehrklassen-Klassifikation. Bei Multi-Label würde man Sigmoid-Ausgaben + Binary Crossentropy nehmen (`docs/01` Abschnitt 5). |

---

## 2. Teil 1 – Bilder: Warum ein CNN und wie wähle ich die Architektur?

### 2.1 Warum CNN statt kNN/Bayes/Baum auf Pixeln?

| Kriterium | kNN/Bayes/Baum auf Rohpixeln | CNN |
|---|---|---|
| Eingabedimension | 128·128·3 = 49 152 Zahlen → „Fluch der Dimensionalität“ | lernt selbst kompakte Merkmale |
| Verschiebung/Skalierung des Roboters im Bild | jedes Pixel ist ein eigenes Merkmal → kleine Verschiebung = komplett anderes Beispiel | Faltung + Pooling sind verschiebungstolerant |
| Datenbedarf | enorm | mit Augmentierung + einigen hundert Bildern machbar; mit Transfer Learning noch weniger |
| Aufgabe | – | fordert explizit ein CNN |

→ CNN ist alternativlos; die klassischen Verfahren setzen wir dort ein, wo sie stark sind: auf **wenigen, handgemachten Merkmalen** (Teil 2).

### 2.2 Architekturentscheidungen (Startwerte und wie man sie variiert)

| Entscheidung | Startwert (Baseline) | Variation in der Studie | Woran erkenne ich, was besser ist? |
|---|---|---|---|
| Bildgröße | 128×128 | 96 / 160 / 224 | Größer = mehr Details, langsamer, mehr Overfitting bei wenig Daten. Wenn val_acc bei 96 ≈ 128 → 96 reicht. |
| Farbe vs. Graustufen | Farbe | Graustufen | Posen hängen von Form ab, nicht Farbe → Graustufen kann gleich gut und robuster gegen Roboterfarbe (orange KUKA vs. weiß) sein. Testen! |
| Anzahl Conv-Blöcke | 3 (32-64-128) | 2 / 4 | Zu wenig → Underfitting (train_acc niedrig). Zu viel → Overfitting (Schere) und langsam. |
| Filtergröße | 3×3 | 5×5 | 3×3 ist Standard (zwei 3×3 ≈ ein 5×5 mit weniger Parametern). 5×5 testen = Pflichtpunkt „Filtergrößen“. |
| Pooling | Max | Average | Max hebt stärkste Antwort hervor (Kanten) – meist besser für Formen. |
| BatchNorm | an | aus | Stabilisiert, erlaubt höhere Lernrate; **Achtung**: Momentum 0.9 bei kleinen Datensätzen (siehe `cnn.py`). |
| Flatten vs. GlobalAveragePooling | Flatten | GAP | GAP: viel weniger Parameter → weniger Overfitting, oft gleich gut. |
| Dense-Neuronen | 128 | 64 / 256 | Mehr Neuronen = mehr Kapazität *im Kopf* – lohnt nur, wenn Underfitting. |
| Dropout | 0.3 | 0 / 0.5 | 0 → Overfitting zeigen; 0.5 → ggf. Underfitting. Die drei Kurven nebeneinander sind eine perfekte Abbildung. |
| Aktivierung | ReLU | ELU, Leaky ReLU, tanh, GELU/Swish | ReLU ist Standard. tanh zeigt meist langsamere Konvergenz (Sättigung) → lehrreicher Vergleich. |

### 2.3 Trainingsentscheidungen

| Entscheidung | Startwert | Variation | Faustregeln |
|---|---|---|---|
| Lernrate | 1e-3 (Adam) | 1e-2, 1e-4 | **Wichtigster Hyperparameter.** Zu groß: Loss springt/NaN. Zu klein: Kurve flach. Immer als erstes optimieren. |
| Optimierer | Adam | SGD+Momentum (lr 1e-2), RMSprop, AdamW | Adam = robuster Allrounder. SGD braucht ~10× größere Lernrate, konvergiert langsamer, generalisiert manchmal besser. |
| Batchgröße | 32 | 8, 64 | Klein: rauschiger, oft bessere Generalisierung, langsamer. Groß: glatter, schneller, braucht ggf. höhere Lernrate. |
| Epochen / Early Stopping | max 40, ES auf `val_loss`, patience 6 | ES aus (feste Epochen) | ES aus → zeigt Overfitting in der Kurve (gewollte Abbildung!). `restore_best_weights` = Modell vom besten Punkt behalten. |
| Loss | Sparse Categorical Crossentropy | Label Smoothing 0.1, Focal Loss | CE ist Standard für Mehrklassen. Smoothing = weniger überkonfident. Focal = Fokus auf schwere Beispiele/seltene Klassen. |
| Klassen-Gewichte | aus | an | Wenn eine Klasse < halb so häufig wie die größte ist. |
| Augmentierung | light | none, strong | none → Overfitting-Referenz; strong → kann Underfitting erzeugen, wenn Daten zu stark verfremdet werden. |

### 2.4 Symptom → Maßnahme (Fehlersuche beim Training)

| Symptom in den Kurven | Diagnose | Maßnahmen (in dieser Reihenfolge probieren) |
|---|---|---|
| Loss = `NaN` oder explodiert | Lernrate zu groß / numerisch instabil | Lernrate ÷10; BatchNorm an; Gradient-Clipping (`optimizer_kwargs: {clipnorm: 1.0}`) |
| Train-Loss sinkt kaum, train_acc ≈ Zufall | Underfitting oder kaputte Pipeline | 1) Labels/Bilder stichprobenartig prüfen (`plot_misclassified`) 2) Lernrate ×10 3) mehr Kapazität 4) Augmentierung schwächer |
| Train-Acc hoch, Val-Acc niedrig (Schere) | Overfitting | mehr Daten/Augmentierung → Dropout ↑ → kleineres Netz/GAP → Early Stopping → Weight Decay (AdamW) |
| Val-Loss schwankt stark | Validierungsmenge zu klein oder Lernrate zu groß | Lernrate ↓, Batch ↑, mehr Val-Daten, ReduceLROnPlateau |
| Val-Acc bleibt lange exakt bei 1/Klassen, Train steigt | BatchNorm-Statistiken hinken hinterher (kleiner Datensatz) | `bn_momentum: 0.9` (Standard hier) oder BatchNorm aus |
| Plateau, dann nichts mehr | Lernrate zu groß für Feinabstimmung | `reduce_lr.enabled: true` |
| Eine Klasse wird nie vorhergesagt | Klassen unausgewogen oder Klasse nicht unterscheidbar | Klassen-Gewichte; Konfusionsmatrix lesen: mit welcher Klasse verwechselt? Labeling-Regel prüfen |
| Test deutlich schlechter als Val | Val-Daten „geleakt“ (gleiche Quellbilder) oder Testdaten anders verteilt | gruppierten Split prüfen; Datenquellen vergleichen |

### 2.5 Transfer Learning: Welche 3 Modelle?

**Kriterien:** unterschiedliche Architekturfamilien (sonst zeigt der Vergleich nichts), passende Größe für CPU-Training, Verfügbarkeit in Keras.

| Modell | Parameter | Charakter | Warum im Vergleich |
|---|---|---|---|
| **MobileNetV2** | 3,5 M | klein, schnell, für Mobilgeräte | Kandidat für die Live-Demo (FPS) |
| **ResNet50** | 25 M | klassischer Standard, Residual-Verbindungen | Referenz, oft sehr robust |
| **EfficientNetB0** | 5,3 M | moderne, effizient skalierte Architektur | bestes Verhältnis Genauigkeit/Größe |
| Alternativen: VGG16 (138 M, einfach, langsam), DenseNet121 (8 M), InceptionV3 (24 M, 299 px) | | | falls eines der drei Probleme macht |

**Vorgehen je Modell:** 1) eingefroren trainieren (schnell, stabil) → 2) Fine-Tuning der obersten 20–30 Schichten mit lr 1e-5 → 3) Varianten: Dropout, Dense-Größe, Augmentierung, Anzahl aufgetauter Schichten.
**Interpretation:** TL meist deutlich besser bei wenig Daten; eigenes CNN schneller und einfacher. Beides ehrlich gegenüberstellen (Accuracy, Macro-F1, Parameter, Trainingszeit, Inferenzzeit pro Bild).

---

## 3. Teil 2 – Bewegungen: Welches eigene Verfahren?

### 3.1 Die Lage
- Wenige Beispiele (vielleicht 25–60 Clips je Klasse)
- Wenige, aussagekräftige Merkmale (14 Zahlen je Bahn, `features.py`)
- Pflicht: Verfahren aus der Vorlesung, selbst gebaut, parametriert

Genau hier glänzen klassische Verfahren – ein CNN wäre hier *falsch* (zu wenig Daten, kein Bild-Input).

### 3.2 Vergleich der Kandidaten

| Verfahren | Stärken | Schwächen | Wichtigste Parameter | Wann wählen |
|---|---|---|---|---|
| **kNN** (Kap. 8) | kein Training, intuitiv, nichtlineare Grenzen | braucht Skalierung, langsam bei vielen Daten (hier egal), k wählen | k (3–7), Distanz, gewichtet | Startpunkt; sehr gut, wenn Klassen „Klumpen“ im Merkmalsraum bilden |
| **Naive Bayes** (Kap. 6) | sehr wenig Daten reichen, schnell, liefert Wahrscheinlichkeiten | Unabhängigkeitsannahme; Merkmale müssen grob normalverteilt sein | var_smoothing | Baseline mit minimalem Datenhunger |
| **Entscheidungsbaum** (Kap. 7) | **erklärbar** (Regeln drucken!), keine Skalierung nötig | overfittet schnell, instabil bei kleinen Daten | max_depth (3–6), min_samples_leaf | wenn Interpretierbarkeit wichtig ist (Präsentation!) |
| **Perzeptron** (Kap. 9) | einfachstes lernendes Verfahren, Konvergenzplot | nur linear trennbare Klassen | lr, epochs | zeigt, ob Klassen linear trennbar sind → Brücke zum MLP |
| **MLP + Backprop** (Kap. 10/11) | nichtlinear, flexibel, meist beste Genauigkeit | mehr Daten nötig, Lernrate/Epochen einstellen, weniger erklärbar | hidden, lr, epochs, l2 | wenn Perzeptron scheitert und kNN nicht reicht |

### 3.3 Entscheidungsverfahren (so gehen wir vor – und so steht es in der Ausarbeitung)

1. `python scripts/train_motion.py --compare` → Kreuzvalidierungs-Genauigkeit ± Streuung aller Kandidaten
2. Für die 2–3 besten: Parameter variieren (k = 1…15; Tiefe 2…8; Neuronen 4/8/16/32; Lernrate) → Plot „Parameter vs. CV-Genauigkeit“
3. Wählen nach **drei Kriterien in dieser Reihenfolge:** (a) CV-Genauigkeit, (b) kleine Streuung (Robustheit), (c) Einfachheit/Erklärbarkeit – bei Gleichstand gewinnt das einfachere Verfahren (Ockhams Rasiermesser)
4. Konfusionsmatrix des Gewinners interpretieren: *Welche Bewegungen werden verwechselt und warum (physikalisch plausibel)?* – z. B. kurze PTP ≈ LIN, kleiner CIRC-Bogen ≈ PTP
5. Zusätzlich den Entscheidungsbaum zeigen, auch wenn er nicht gewinnt: seine Regeln (`baum_regeln.txt`) sind die beste Erklärung der Merkmale

### 3.4 Merkmale wählen (Feature Engineering)

Frage: *Welche Zahl unterscheidet die Klassen physikalisch?*

| Merkmal | LIN | CIRC | PTP | sonstiges |
|---|---|---|---|---|
| straightness (Luftlinie/Pfad) | ≈ 1 | < 1 | < 1 | beliebig, oft klein |
| line_residual | ≈ 0 | groß | mittel | groß |
| circle_residual | groß (∞ Radius) | ≈ 0 | mittel | groß |
| heading_change_std | ≈ 0 | klein (gleichmäßig) | größer | groß |
| n_speed_peaks | 1 | 1 | 1 | > 1 (Stop-and-go) oder 0 (Stillstand) |
| direction_reversals | 0 | 0 | 0 | > 0 (Zickzack) |

Wenn ein Merkmal in der Praxis nicht trennt (z. B. wegen Kamerablickwinkel), weglassen und begründen. Das ist ein echtes, bewertbares Ergebnis.

---

## 4. Daten-Entscheidungen

| Frage | Empfehlung | Begründung |
|---|---|---|
| Wie viele Bilder je Klasse? | ≥ 150, besser 300 | darunter wird das eigene CNN kaum generalisieren; TL kommt mit weniger aus |
| Split-Verhältnis | 70/15/15, gruppiert nach Quellbild, stratifiziert | Standard; Gruppierung verhindert Leakage |
| Testdaten wann anfassen? | **einmal**, ganz am Ende, für die finale Tabelle | sonst optimiert man unbewusst auf den Test → geschönte Zahl |
| Was ist „Nichts davon“? | Roboter in anderen Posen **und** Nicht-Roboter | sonst erkennt das Netz „Roboter ja/nein“ statt Posen |
| Augmentierung erlaubt? | Flip horizontal, Rotation ±10°, Zoom, Verschiebung, Helligkeit/Kontrast | alles label-erhaltend; **nie** vertikal spiegeln |
| Bilder aus dem Internet | Quelle + Lizenz im Manifest, nur für Lehre/Prüfung verwenden, nicht weiterverbreiten | Dokumentationspflicht „Ursprung“ |

---

## 5. Entscheidungen in Teil 3 (System)

| Frage | Optionen | Empfehlung |
|---|---|---|
| Welches Posenmodell live? | bestes eigenes CNN vs. bestes TL | das mit bestem Macro-F1 **bei akzeptabler FPS** (MobileNetV2 oder eigenes CNN); in der Ausarbeitung begründen |
| ROI live finden | feste Box (Kamera fest), OpenCV-Tracker, Detektor (YOLO erlaubt) | feste Box oder Tracker – einfach und zuverlässig im Labor |
| TCP-Tracking | Farbmarker (HSV), CSRT-Box, Bewegungsschwerpunkt | **Farbmarker** – robust, 20 Zeilen Code, erklärbar |
| Fensterlänge Bewegung | 1–3 s | 2 s; kürzer = schneller, aber kurze Bögen sehen gerade aus |
| Glättung Pose | Mittel der letzten n Vorhersagen | n = 5 gegen Flackern |

---

## 6. Wie man Entscheidungen in der Ausarbeitung formuliert (Vorlage)

> **Entscheidung:** Lernrate 1e-3 (Adam).
> **Alternativen geprüft:** 1e-2 (Lauf `cnn_lr_1e-2`: Val-Loss oszilliert, bestes val_acc 0.71), 1e-4 (Lauf `cnn_lr_1e-4`: nach 40 Epochen noch steigend, val_acc 0.78).
> **Ergebnis:** 1e-3 erreicht val_acc 0.86 nach 18 Epochen (Early Stopping).
> **Interpretation:** 1e-2 ist zu groß (Sprünge im Loss zeigen Überschießen des Minimums), 1e-4 zu klein (Konvergenz nicht erreicht). Abbildung X zeigt die drei Kurven.

Diese vier Zeilen pro Hyperparameter sind genau das, was „beschreiben und interpretieren“ bedeutet.
