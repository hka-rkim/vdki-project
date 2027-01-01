from dataclasses import dataclass, field


@dataclass
class ModelConfig:
    dropout: float
    name: str = "baseline"
    channels: list[int] = field(default_factory=list)
    pretrained: bool = False
    unfreeze_blocks: int | None = None
    pooling: str = "cls"
    wrist_view: bool = False


@dataclass
class DatasetConfig:
    run: str
    size: int
    margin: float
    augment: bool = False
    mix_blender: bool = False
    extra_train_runs: list[str] = field(default_factory=list)
    manifest: str = "manifest.jsonl"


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
    label_smoothing: float = 0.0
    angle_loss_weight: float = 0.0
    focal_gamma: float = 0.0
    accumulate_grad_batches: int = 1
    use_class_weights: bool = False
    link_loss_weight: float = 2.0
    keypoint_loss_weight: float = 1.0
