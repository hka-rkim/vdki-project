from dataclasses import dataclass, field


@dataclass
class ModelConfig:
    dropout: float
    name: str = "baseline"
    channels: list[int] = field(default_factory=list)
    pretrained: bool = False


@dataclass
class DatasetConfig:
    run: str
    size: int
    margin: float


@dataclass
class OptimizerConfig:
    lr: float
    weight_decay: float
    head_lr: float | None = None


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
    experiment_name: str = "01_baseline"
