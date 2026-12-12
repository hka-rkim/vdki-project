from torch import Tensor, nn
from transformers import Dinov2Config, Dinov2Model

from .pose import ImageNetModel

REVISION = "f9e44c814b77203eaa57a6bdbbd535f21ede1415"


class DinoFeatures(nn.Module):
    """Use the CLS token of the DINOv2 ViT-B/14 encoder."""

    def __init__(self, pretrained: bool, unfreeze_blocks: int | None = None) -> None:
        super().__init__()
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
        return self.encoder(pixel_values=images).last_hidden_state[:, 0]


def dinov2_classifier(dropout: float, pretrained: bool, unfreeze_blocks: int | None = None) -> ImageNetModel:
    backbone = DinoFeatures(pretrained, unfreeze_blocks=unfreeze_blocks)
    return ImageNetModel(backbone, backbone.encoder.config.hidden_size, dropout)
