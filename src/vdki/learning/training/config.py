from dataclasses import dataclass


@dataclass
class ModelConfig:
    channels: list[int]
    dropout: float


@dataclass
class DatasetConfig:
    run: str
    size: int
    margin: float


@dataclass
class OptimizerConfig:
    lr: float
    weight_decay: float


@dataclass
class TrainingConfig:
    model: ModelConfig
    dataset: DatasetConfig
    optimizer: OptimizerConfig
    seed: int
    batch_size: int
    epochs: int
    patience: int
    tracking: str
    project: str
    entity: str | None = None
