"""Transfer Learning (Aufgabe 1.7): vortrainiertes Basisnetz + eigener Klassifikationskopf.

Idee: Ein auf ImageNet (1,2 Mio. Bilder) trainiertes Netz hat bereits gelernt, Kanten, Formen
und Texturen zu erkennen. Wir "leihen" uns diese Merkmalsextraktion und trainieren nur noch
den kleinen Kopf (Dense-Schichten) für unsere 5 Posen. Dafür reichen wenige hundert Bilder.

Zwei Phasen (beide über die Konfiguration steuerbar):
    Phase 1 (frozen):      Basis eingefroren, nur Kopf lernt           -> schnelle, stabile Basis
    Phase 2 (fine-tuning): oberste N Schichten der Basis auftauen,
                           sehr kleine Lernrate (z. B. 1e-5)           -> oft ein paar Prozent besser

Welche drei Basismodelle? Nimm bewusst UNTERSCHIEDLICHE Familien, damit der Vergleich etwas aussagt:
    MobileNetV2   (klein, schnell, gut für CPU/Live-Demo)
    ResNet50      (klassisch, Residual-Verbindungen, mittelgroß)
    EfficientNetB0 (moderne Architektur, sehr gutes Verhältnis Genauigkeit/Größe)
    Alternativen: VGG16 (einfach, groß), DenseNet121, InceptionV3
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

try:
    import keras
except ImportError:  # pragma: no cover
    from tensorflow import keras  # type: ignore

from robotpose.data.augment import build_keras_augmentation

# name -> (Konstruktor, Modul mit preprocess_input, empfohlene Eingabegröße)
BASE_MODELS: dict[str, tuple] = {
    "MobileNetV2": (keras.applications.MobileNetV2, keras.applications.mobilenet_v2, 224),
    "ResNet50": (keras.applications.ResNet50, keras.applications.resnet50, 224),
    "EfficientNetB0": (keras.applications.EfficientNetB0, keras.applications.efficientnet, 224),
    "VGG16": (keras.applications.VGG16, keras.applications.vgg16, 224),
    "DenseNet121": (keras.applications.DenseNet121, keras.applications.densenet, 224),
    "InceptionV3": (keras.applications.InceptionV3, keras.applications.inception_v3, 299),
}


@keras.saving.register_keras_serializable(package="robotpose")
class BasePreprocess(keras.layers.Layer):
    """Wendet das zum Basisnetz passende `preprocess_input` an (serialisierbar, damit das Modell ladbar bleibt)."""

    def __init__(self, base_name: str, **kwargs):
        super().__init__(**kwargs)
        self.base_name = base_name
        self._fn = BASE_MODELS[base_name][1].preprocess_input

    def call(self, inputs):
        return self._fn(inputs)

    def get_config(self):
        cfg = super().get_config()
        cfg["base_name"] = self.base_name
        return cfg


@dataclass
class TransferConfig:
    base_model: str = "MobileNetV2"
    input_shape: tuple[int, int, int] = (128, 128, 3)
    n_classes: int = 5
    resize_to: int | None = 224          # Bilder im Modell auf Basis-Größe skalieren (None = so lassen)
    weights: str | None = "imagenet"     # None nur für Tests ohne Internet
    pooling: str = "avg"                 # "avg" | "max" (Global Pooling nach der Basis)
    dense_units: list[int] = field(default_factory=lambda: [128])
    dropout: float = 0.3
    activation: str = "relu"
    augmentation: str = "light"
    seed: int = 42

    def to_dict(self) -> dict:
        d = asdict(self)
        d["input_shape"] = list(self.input_shape)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "TransferConfig":
        d = dict(d)
        if "input_shape" in d:
            d["input_shape"] = tuple(d["input_shape"])
        return cls(**d)


def build_transfer_model(cfg: TransferConfig) -> tuple[keras.Model, keras.Model]:
    """Baut Gesamtmodell (nicht kompiliert). Rückgabe: (modell, basis) - die Basis wird zum Auftauen gebraucht."""
    if cfg.base_model not in BASE_MODELS:
        raise ValueError(f"Unbekanntes Basismodell '{cfg.base_model}'. Erlaubt: {list(BASE_MODELS)}")
    ctor, _, _ = BASE_MODELS[cfg.base_model]

    inputs = keras.Input(shape=cfg.input_shape, name="bild_uint8")
    x = inputs
    if cfg.input_shape[-1] == 1:  # Graustufen -> 3 Kanäle, vortrainierte Netze erwarten RGB
        x = keras.layers.Concatenate(name="gray_to_rgb")([x, x, x])
    if cfg.resize_to and (cfg.resize_to, cfg.resize_to) != tuple(cfg.input_shape[:2]):
        x = keras.layers.Resizing(cfg.resize_to, cfg.resize_to, name="resize_fuer_basis")(x)
    if cfg.augmentation != "none":
        # Augmentierung im 0..1-Bereich, danach zurück auf 0..255 für preprocess_input
        x = keras.layers.Rescaling(1.0 / 255.0)(x)
        x = build_keras_augmentation(cfg.augmentation, seed=cfg.seed)(x)
        x = keras.layers.Rescaling(255.0)(x)
    x = BasePreprocess(cfg.base_model, name="preprocess_input")(x)

    side = cfg.resize_to or cfg.input_shape[0]
    base = ctor(include_top=False, weights=cfg.weights, input_shape=(side, side, 3), pooling=cfg.pooling)
    base.trainable = False
    # training=False: BatchNorm der Basis bleibt im Inferenzmodus - auch später beim Fine-Tuning wichtig!
    x = base(x, training=False)

    for i, units in enumerate(cfg.dense_units, start=1):
        x = keras.layers.Dense(units, activation=cfg.activation, name=f"kopf_dense{i}")(x)
        if cfg.dropout > 0:
            x = keras.layers.Dropout(cfg.dropout, name=f"kopf_dropout{i}")(x)
    outputs = keras.layers.Dense(cfg.n_classes, activation="softmax", name="klassen")(x)
    model = keras.Model(inputs, outputs, name=f"transfer_{cfg.base_model}")
    return model, base


def unfreeze_top_layers(base: keras.Model, n_layers: int) -> int:
    """Taut die obersten `n_layers` Schichten der Basis auf (BatchNorm bleibt eingefroren). Rückgabe: Anzahl aufgetaut."""
    base.trainable = True
    cut = max(0, len(base.layers) - n_layers)
    n = 0
    for i, layer in enumerate(base.layers):
        if i < cut or isinstance(layer, keras.layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = True
            n += 1
    return n
