# models/ – finale Modelle für Demo und Abgabe

Nicht in Git (Größe). Hierher werden die **ausgewählten** Läufe kopiert (kompletter Run-Ordner, damit
`labels.json` und `preprocess.json` dabei sind):

```
models/
├── pose_final/            bestes eigenes CNN oder TL-Modell für die Demo: model.keras, labels.json, preprocess.json, metrics.json
├── cnn_final/             bestes eigenes CNN (Pflicht: speichern)
├── transfer_mobilenetv2/  bestes MobileNetV2-Modell
├── transfer_resnet50/
├── transfer_efficientnetb0/
└── motion_final/          motion_model.pkl (Skalierer + eigener Klassifikator + Klassen)
```

Laden im Code: `robotpose.training.train.load_run_model("models/pose_final")`,
`robotpose.motion.classifiers.MotionModelBundle.load("models/motion_final/motion_model.pkl")`.
