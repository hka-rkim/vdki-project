"""Eigenes CNN ohne Transfer Learning (Aufgabe 1.5) - vollständig über eine Konfiguration steuerbar.

Alle in der Aufgabe geforderten Stellschrauben sind Parameter:
    Anzahl Schichten (conv_blocks), Neuronen (dense_units), Filtergrößen (kernel_size),
    Aktivierungsfunktion (activation), Aufbau (batch_norm, pooling, dropout, global_pooling).
Optimierer, Lernrate, Loss, Batchgröße, Epochen gehören zum TRAINING -> training/train.py.

Aufbau (Standard):
    Input(H,W,C) -> Rescaling(1/255) -> [Augmentierung, nur im Training]
      -> [Conv(f) -> BN -> Aktivierung] x convs_per_block -> MaxPool -> (Dropout)      je Block
      -> Flatten oder GlobalAveragePooling
      -> Dense(u) -> Dropout                                                             je Dense-Layer
      -> Dense(n_classes, softmax)
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

try:
    import keras
except ImportError:  # pragma: no cover
    from tensorflow import keras  # type: ignore

from robotpose.data.augment import build_keras_augmentation


@dataclass
class CNNConfig:
    input_shape: tuple[int, int, int] = (128, 128, 3)
    n_classes: int = 5
    conv_blocks: list[int] = field(default_factory=lambda: [32, 64, 128])  # Filter je Block
    convs_per_block: int = 1
    kernel_size: int = 3
    pool: str = "max"                 # "max" | "avg"
    activation: str = "relu"          # relu | elu | selu | gelu | tanh | leaky_relu | swish ...
    batch_norm: bool = True
    bn_momentum: float = 0.9          # Keras-Standard 0.99 ist für kleine Datensätze zu träge (siehe build_cnn)
    dropout_conv: float = 0.0         # Dropout nach jedem Block (0 = aus)
    global_pooling: bool = False      # True: GlobalAveragePooling statt Flatten (weniger Parameter)
    dense_units: list[int] = field(default_factory=lambda: [128])
    dropout_dense: float = 0.3
    augmentation: str = "light"       # none | light | strong
    seed: int = 42

    def to_dict(self) -> dict:
        d = asdict(self)
        d["input_shape"] = list(self.input_shape)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "CNNConfig":
        d = dict(d)
        if "input_shape" in d:
            d["input_shape"] = tuple(d["input_shape"])
        return cls(**d)


def _activation_layer(name: str):
    """Aktivierung als eigener Layer, damit auch 'leaky_relu' u. ä. funktionieren."""
    if name == "leaky_relu":
        return keras.layers.LeakyReLU(negative_slope=0.1)
    return keras.layers.Activation(name)


def build_cnn(cfg: CNNConfig) -> keras.Model:
    """Baut das (noch nicht kompilierte) CNN laut Konfiguration.

    Hinweis BatchNorm: Im Training normiert BN mit der Statistik des aktuellen Batches, bei der Validierung mit
    gleitenden Mittelwerten. Mit Momentum 0.99 brauchen diese ~500+ Schritte, um sich einzupendeln - bei wenigen
    hundert Bildern (wenige Schritte je Epoche) ist die Validierungs-Accuracy dann lange Zufall, obwohl das
    Training läuft. Deshalb Standard bn_momentum=0.9.
    """
    bn = lambda name: keras.layers.BatchNormalization(momentum=cfg.bn_momentum, name=name)  # noqa: E731
    inputs = keras.Input(shape=cfg.input_shape, name="bild_uint8")
    x = keras.layers.Rescaling(1.0 / 255.0, name="rescaling_0_1")(inputs)
    if cfg.augmentation != "none":
        x = build_keras_augmentation(cfg.augmentation, seed=cfg.seed)(x)

    for b, filters in enumerate(cfg.conv_blocks, start=1):
        for c in range(cfg.convs_per_block):
            x = keras.layers.Conv2D(filters, cfg.kernel_size, padding="same",
                                    use_bias=not cfg.batch_norm, name=f"block{b}_conv{c + 1}")(x)
            if cfg.batch_norm:
                x = bn(f"block{b}_bn{c + 1}")(x)
            x = _activation_layer(cfg.activation)(x)
        pool_cls = keras.layers.MaxPooling2D if cfg.pool == "max" else keras.layers.AveragePooling2D
        x = pool_cls(pool_size=2, name=f"block{b}_pool")(x)
        if cfg.dropout_conv > 0:
            x = keras.layers.Dropout(cfg.dropout_conv, name=f"block{b}_dropout")(x)

    x = keras.layers.GlobalAveragePooling2D(name="gap")(x) if cfg.global_pooling else keras.layers.Flatten(name="flatten")(x)

    for i, units in enumerate(cfg.dense_units, start=1):
        # BatchNorm auch im Dense-Teil: hält die Logits zu Beginn klein. Ohne das können nach Flatten
        # (viele Merkmale mit Varianz ~1) riesige Startlogits entstehen -> "tote" ReLUs, Netz lernt nichts.
        x = keras.layers.Dense(units, use_bias=not cfg.batch_norm, name=f"dense{i}")(x)
        if cfg.batch_norm:
            x = bn(f"dense{i}_bn")(x)
        x = _activation_layer(cfg.activation)(x)
        if cfg.dropout_dense > 0:
            x = keras.layers.Dropout(cfg.dropout_dense, name=f"dense{i}_dropout")(x)

    outputs = keras.layers.Dense(cfg.n_classes, activation="softmax", name="klassen")(x)
    return keras.Model(inputs, outputs, name="eigenes_cnn")


def count_params(model: keras.Model) -> dict[str, int]:
    """Trainierbare / nicht trainierbare Parameter (für die Tabelle 'Netzarchitekturen')."""
    trainable = int(sum(keras.ops.size(w) for w in model.trainable_weights))
    non_trainable = int(sum(keras.ops.size(w) for w in model.non_trainable_weights))
    return {"trainable": trainable, "non_trainable": non_trainable, "total": trainable + non_trainable}
