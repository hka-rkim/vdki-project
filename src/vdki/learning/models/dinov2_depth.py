"""Fusion of DINOv2 CLS features with monocular depth from Depth Anything V2."""

import torch
from torch import Tensor, nn
from transformers import DepthAnythingConfig, DepthAnythingForDepthEstimation

from .dinov2 import DinoFeatures
from .pose import ImageNetModel

DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
DEPTH_EPS = 1e-6


class DinoDepthBackbone(nn.Module):
    """Run DINOv2 RGB encoder alongside a frozen Depth Anything V2 estimator."""

    def __init__(self, pretrained: bool, unfreeze_blocks: int | None = None) -> None:
        super().__init__()
        self.rgb = DinoFeatures(pretrained, unfreeze_blocks=unfreeze_blocks, pooling="cls")
        self.depth_estimator = (
            DepthAnythingForDepthEstimation.from_pretrained(DEPTH_MODEL_ID, use_safetensors=True)
            if pretrained
            else DepthAnythingForDepthEstimation(DepthAnythingConfig())
        )
        self.depth_estimator.eval()
        self.depth_estimator.requires_grad_(False)

    def train(self, mode: bool = True) -> "DinoDepthBackbone":
        super().train(mode)
        self.depth_estimator.eval()
        return self

    def extract(self, images: Tensor) -> tuple[Tensor, Tensor]:
        rgb_features: Tensor = self.rgb(images)
        with torch.no_grad():
            depth: Tensor = self.depth_estimator(pixel_values=images).predicted_depth
        depth = depth.unsqueeze(1)
        mean = depth.mean(dim=(2, 3), keepdim=True)
        std = depth.std(dim=(2, 3), keepdim=True).clamp_min(DEPTH_EPS)
        return rgb_features, (depth - mean) / std


class DepthFusionNeck(nn.Module):
    """Encode a normalized monocular depth map with CoordConv and fuse with RGB features."""

    def __init__(self, rgb_width: int, depth_width: int = 128, fusion_width: int = 256) -> None:
        super().__init__()
        self.depth_encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, depth_width, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, depth_width),
            nn.GELU(),
            nn.Conv2d(depth_width, depth_width, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, depth_width),
            nn.GELU(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(rgb_width + depth_width, fusion_width),
            nn.LayerNorm(fusion_width),
            nn.GELU(),
        )
        self.out_features = fusion_width

    def forward(self, rgb_features: Tensor, depth_map: Tensor) -> Tensor:
        batch, _, height, width = depth_map.shape
        ys = torch.linspace(-1.0, 1.0, height, device=depth_map.device, dtype=depth_map.dtype)
        xs = torch.linspace(-1.0, 1.0, width, device=depth_map.device, dtype=depth_map.dtype)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        coords = torch.stack((grid_x, grid_y), dim=0).unsqueeze(0).expand(batch, -1, -1, -1)
        depth_features = self.depth_encoder(torch.cat((depth_map, coords), dim=1)).mean(dim=(2, 3))
        fused: Tensor = self.fusion(torch.cat((rgb_features, depth_features), dim=1))
        return fused


class DinoDepthModel(ImageNetModel):
    """DINOv2 RGB + frozen Depth Anything V2 fusion classifier."""

    backbone: DinoDepthBackbone
    neck: DepthFusionNeck

    def __init__(
        self,
        backbone: DinoDepthBackbone,
        neck: DepthFusionNeck,
        dropout: float,
        predict_angles: bool = False,
    ) -> None:
        super().__init__(backbone, neck.out_features, dropout, neck=neck, predict_angles=predict_angles)

    def _encode(self, inputs: Tensor) -> Tensor:
        rgb_features, depth_map = self.backbone.extract(inputs)
        fused: Tensor = self.neck(rgb_features, depth_map)
        encoded: Tensor = self.dropout(fused)
        return encoded


def dinov2_depth_classifier(
    dropout: float,
    pretrained: bool,
    unfreeze_blocks: int | None = None,
    predict_angles: bool = False,
) -> DinoDepthModel:
    backbone = DinoDepthBackbone(pretrained, unfreeze_blocks=unfreeze_blocks)
    hidden_size = int(backbone.rgb.encoder.config.hidden_size)
    neck = DepthFusionNeck(hidden_size)
    return DinoDepthModel(backbone, neck, dropout, predict_angles=predict_angles)
