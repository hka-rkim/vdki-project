from vdki.learning.training.config import ModelConfig

from .baseline import BaselineCNN
from .keypoint_mlp import KeypointMLP
from .pose import TwoHeadModel

__all__ = ["BaselineCNN", "build_model"]


def build_model(config: ModelConfig, *, initialize: bool = True) -> TwoHeadModel:
    """Skip pretrained downloads when restoring a complete checkpoint."""
    pretrained = initialize and config.pretrained
    match config.name:
        case "baseline":
            return BaselineCNN(config.channels, config.dropout)
        case "keypoint_mlp":
            return KeypointMLP(config.channels, config.dropout)
        case "resnet50":
            from .resnet import resnet_classifier

            return resnet_classifier(config.dropout, pretrained)
        case "dinov2":
            from .dinov2 import dinov2_classifier

            return dinov2_classifier(config.dropout, pretrained, unfreeze_blocks=config.unfreeze_blocks)
        case _:
            raise ValueError(f"Unknown model: {config.name}")
