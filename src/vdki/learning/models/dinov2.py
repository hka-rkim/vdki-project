import torch
from torch import Tensor, nn
from transformers import Dinov2Config, Dinov2Model

from .pose import ImageNetModel

REVISION = "f9e44c814b77203eaa57a6bdbbd535f21ede1415"
POOLING_MODES = frozenset({"cls", "spatial"})


class DinoFeatures(nn.Module):
    """Extract the CLS token or 2D patch grid from the DINOv2 ViT-B/14 encoder."""

    def __init__(self, pretrained: bool, unfreeze_blocks: int | None = None, pooling: str = "cls") -> None:
        super().__init__()
        if pooling not in POOLING_MODES:
            raise ValueError(f"Unsupported pooling mode: {pooling}")
        self.pooling = pooling
        self.frozen = unfreeze_blocks == 0
        self.encoder = (
            Dinov2Model.from_pretrained("facebook/dinov2-base", revision=REVISION, use_safetensors=True)
            if pretrained
            else Dinov2Model(Dinov2Config(image_size=518))
        )
        self.encoder.train()  # from_pretrained returns a module in evaluation mode.
        # Keep the original position grid fixed during deterministic bicubic interpolation.
        self.encoder.embeddings.position_embeddings.requires_grad_(False)
        if unfreeze_blocks is not None:
            blocks = self.encoder.encoder.layer
            if not 0 <= unfreeze_blocks <= len(blocks):
                raise ValueError(f"unfreeze_blocks must be between 0 and {len(blocks)}, got {unfreeze_blocks}")
            self.encoder.requires_grad_(False)
            if unfreeze_blocks > 0:
                self.encoder.layernorm.requires_grad_(True)
                for layer in blocks[-unfreeze_blocks:]:
                    layer.requires_grad_(True)

    def forward(self, images: Tensor) -> Tensor:
        cls_token, patches = self.tokens(images)
        return cls_token if self.pooling == "cls" else patches

    def tokens(self, images: Tensor) -> tuple[Tensor, Tensor]:
        """Return the CLS token (B, C) and the patch grid (B, C, H, W)."""
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.frozen):
            tokens: Tensor = self.encoder(pixel_values=images).last_hidden_state
        patch_size = self.encoder.config.patch_size
        patch_h, patch_w = (patch_size, patch_size) if isinstance(patch_size, int) else (patch_size[0], patch_size[1])
        grid_h, grid_w = images.shape[-2] // patch_h, images.shape[-1] // patch_w
        return tokens[:, 0], tokens[:, 1:].transpose(1, 2).reshape(images.shape[0], -1, grid_h, grid_w)


class SpatialPatchNeck(nn.Module):
    """CoordConv + multi-query spatial attention pooling over 2D patch grids."""

    def __init__(self, in_channels: int, hidden_channels: int = 128, num_queries: int = 4) -> None:
        super().__init__()
        self.out_features = hidden_channels * num_queries
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels + 2, hidden_channels, kernel_size=1, bias=False),
            nn.GroupNorm(8, hidden_channels),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, hidden_channels),
            nn.GELU(),
        )
        self.attention = nn.Conv2d(hidden_channels, num_queries, kernel_size=1)

    def forward(self, features: Tensor) -> Tensor:
        batch, _, height, width = features.shape
        ys = torch.linspace(-1.0, 1.0, height, device=features.device, dtype=features.dtype)
        xs = torch.linspace(-1.0, 1.0, width, device=features.device, dtype=features.dtype)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        coords = torch.stack((grid_x, grid_y), dim=0).unsqueeze(0).expand(batch, -1, -1, -1)
        spatial = self.conv(torch.cat((features, coords), dim=1))
        weights = self.attention(spatial).flatten(2).softmax(dim=-1)
        pooled = torch.bmm(weights, spatial.flatten(2).transpose(1, 2))
        return pooled.flatten(1)


def dinov2_classifier(
    dropout: float,
    pretrained: bool,
    unfreeze_blocks: int | None = None,
    pooling: str = "cls",
    predict_angles: bool = False,
) -> ImageNetModel:
    backbone = DinoFeatures(pretrained, unfreeze_blocks=unfreeze_blocks, pooling=pooling)
    hidden_size = int(backbone.encoder.config.hidden_size)
    if pooling == "spatial":
        neck = SpatialPatchNeck(hidden_size)
        return ImageNetModel(backbone, neck.out_features, dropout, neck=neck, predict_angles=predict_angles)
    return ImageNetModel(backbone, hidden_size, dropout, predict_angles=predict_angles)
