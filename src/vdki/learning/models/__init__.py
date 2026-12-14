from vdki.learning.training.config import ModelConfig

from .baseline import BaselineCNN
from .keypoint_mlp import KeypointMLP
from .pose import TwoHeadModel

__all__ = ["BaselineCNN", "build_model"]


def build_model(config: ModelConfig, *, initialize: bool = True, predict_angles: bool = False) -> TwoHeadModel:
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

            return dinov2_classifier(
                config.dropout,
                pretrained,
                unfreeze_blocks=config.unfreeze_blocks,
                pooling=config.pooling,
                predict_angles=predict_angles,
            )
        case "dinov2_keypoints":
            from .dinov2_keypoints import dinov2_keypoint_classifier

            return dinov2_keypoint_classifier(
                config.channels, config.dropout, pretrained, unfreeze_blocks=config.unfreeze_blocks
            )
        case "dinov2_depth":
            from .dinov2_depth import dinov2_depth_classifier

            return dinov2_depth_classifier(
                config.dropout,
                pretrained,
                unfreeze_blocks=config.unfreeze_blocks,
                predict_angles=predict_angles,
            )
        case _:
            raise ValueError(f"Unknown model: {config.name}")
