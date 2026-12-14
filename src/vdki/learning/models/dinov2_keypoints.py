"""Fusion of DINOv2 CLS image features with ground-truth 2D keypoints (oracle experiment)."""

import torch
from torch import Tensor, nn

from vdki.dataset.labels import SEMANTIC_KEYPOINTS

from .dinov2 import DinoFeatures
from .pose import ImageNetModel


class KeypointFusionNeck(nn.Module):
    """Encode normalized 2D keypoints and fuse them with DINOv2 image features."""

    def __init__(self, image_width: int, channels: list[int], fusion_width: int = 256) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        width = 2 * len(SEMANTIC_KEYPOINTS)
        for hidden in channels:
            layers.extend([nn.Linear(width, hidden), nn.LayerNorm(hidden), nn.GELU()])
            width = hidden
        self.keypoint_encoder = nn.Sequential(*layers)
        self.fusion = nn.Sequential(
            nn.Linear(image_width + width, fusion_width),
            nn.LayerNorm(fusion_width),
            nn.GELU(),
        )
        self.out_features = fusion_width

    def forward(self, image_features: Tensor, keypoints: Tensor) -> Tensor:
        kp_features: Tensor = self.keypoint_encoder(keypoints)
        fused: Tensor = self.fusion(torch.cat((image_features, kp_features), dim=1))
        return fused


class DinoKeypointModel(ImageNetModel):
    """DINOv2 image encoder fused with normalized 2D keypoints."""

    neck: KeypointFusionNeck

    def __init__(
        self,
        backbone: DinoFeatures,
        neck: KeypointFusionNeck,
        dropout: float,
    ) -> None:
        super().__init__(backbone, neck.out_features, dropout, neck=neck)

    def forward_with_keypoints(self, images: Tensor, keypoints: Tensor) -> tuple[Tensor, Tensor]:
        normalized = (images.float() / 255 - self.mean) / self.std
        image_features: Tensor = self.backbone(normalized)
        fused = self.dropout(self.neck(image_features, keypoints))
        return self.elbow_head(fused), self.wrist_head(fused)


def dinov2_keypoint_classifier(
    channels: list[int],
    dropout: float,
    pretrained: bool,
    unfreeze_blocks: int | None = None,
) -> DinoKeypointModel:
    backbone = DinoFeatures(pretrained, unfreeze_blocks=unfreeze_blocks, pooling="cls")
    hidden_size = int(backbone.encoder.config.hidden_size)
    neck = KeypointFusionNeck(hidden_size, channels)
    return DinoKeypointModel(backbone, neck, dropout)
