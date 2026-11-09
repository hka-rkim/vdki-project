# Experiment-Log – Interpretation aller Läufe (Pflichtteil der Ausarbeitung)

Die Zahlen stehen automatisch in `experiments/runs/summary.csv` bzw. `experiments/runs_motion/summary.csv`.
**Hier steht, was sie bedeuten.** Pro Lauf 2–5 Sätze nach dem Muster *Beobachtung → Ursache → Entscheidung*.
Wird freitags im Experiment-Review gemeinsam ergänzt. Lauf-IDs (Ordnernamen) immer angeben.

Vorlage:

```
### <Lauf-ID>  (<Name>)
- Geändert gegenüber: <Basis-Lauf>  ->  <Parameter>: <alt> -> <neu>
- Beobachtung: val_acc …, val_loss …, beste Epoche …, Kurvenform (Schere? Plateau? Oszillation?)
- Konfusionsmatrix: welche Klassen verwechselt?
- Interpretation: warum vermutlich?
- Entscheidung: übernehmen / verwerfen / weiter untersuchen
```

---

## Lessons learned (gelten für alle Läufe)

- **BatchNorm bei kleinen Datensätzen:** Mit Keras-Standard-Momentum 0.99 blieb im Funktionstest die Validierungs-Accuracy
  bei exakt 1/Klassen (Zufall), obwohl das Training lief – die gleitenden BN-Statistiken hinken bei wenigen Schritten je
  Epoche hinterher. Deshalb `bn_momentum: 0.9` als Standard in `CNNConfig` und BatchNorm auch im Dense-Teil.
  Symptom erkennen: Train-Accuracy steigt, `val_accuracy` konstant 0.2.
- **Kleine Validierungsmenge = zackige Kurve:** Bei 30 Validierungsbildern verändert ein einziges Bild die Accuracy um 3,3 %.
  Schwankungen dieser Größenordnung nicht überinterpretieren; Early Stopping mit `patience ≥ 5` lassen.

---

## Teil 1 – eigenes CNN

### (Baseline auf echten Daten – hier eintragen)

---

## Teil 1 – Transfer Learning

(hier eintragen)

---

## Teil 2 – Bewegungsklassifikation (eigene Verfahren)

### (echte Labordaten – hier eintragen)
