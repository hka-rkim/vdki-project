"""Common classification heads for image and coordinate encoders."""

from torch import Tensor, nn

from vdki.dataset.labels import LABEL_TO_ID


class TwoHeadModel(nn.Module):
    def __init__(self, backbone: nn.Module, width: int, dropout: float) -> None:
        super().__init__()
        self.backbone = backbone
        self.dropout = nn.Dropout(dropout)
        self.elbow_head = nn.Linear(width, len(LABEL_TO_ID))
        self.wrist_head = nn.Linear(width, len(LABEL_TO_ID))

    def forward(self, inputs: Tensor) -> tuple[Tensor, Tensor]:
        features = self.dropout(self.backbone(inputs))
        return self.elbow_head(features), self.wrist_head(features)


class ImageNetModel(TwoHeadModel):
    mean: Tensor
    std: Tensor

    def __init__(self, backbone: nn.Module, width: int, dropout: float) -> None:
        super().__init__(backbone, width, dropout)
        self.register_buffer("mean", Tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", Tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor]:
        return super().forward((images.float() / 255 - self.mean) / self.std)
