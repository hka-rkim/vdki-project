"""Common classification heads for image and coordinate encoders."""

from torch import Tensor, nn

from vdki.dataset.labels import LABEL_TO_ID

ANGLE_COUNT = 5


class TwoHeadModel(nn.Module):
    def __init__(
        self,
        backbone: nn.Module,
        width: int,
        dropout: float,
        neck: nn.Module | None = None,
        predict_angles: bool = False,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.neck = neck
        self.dropout = nn.Dropout(dropout)
        self.elbow_head = nn.Linear(width, len(LABEL_TO_ID))
        self.wrist_head = nn.Linear(width, len(LABEL_TO_ID))
        self.angle_head = nn.Linear(width, ANGLE_COUNT) if predict_angles else None

    def _encode(self, inputs: Tensor) -> Tensor:
        features: Tensor = self.backbone(inputs)
        if self.neck is not None:
            features = self.neck(features)
        encoded: Tensor = self.dropout(features)
        return encoded

    def forward(self, inputs: Tensor) -> tuple[Tensor, Tensor]:
        features = self._encode(inputs)
        return self.elbow_head(features), self.wrist_head(features)

    def forward_with_angles(self, inputs: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        if self.angle_head is None:
            raise ValueError("Model was created without an auxiliary angle head")
        features = self._encode(inputs)
        return self.elbow_head(features), self.wrist_head(features), self.angle_head(features)


class ImageNetModel(TwoHeadModel):
    mean: Tensor
    std: Tensor

    def __init__(
        self,
        backbone: nn.Module,
        width: int,
        dropout: float,
        neck: nn.Module | None = None,
        predict_angles: bool = False,
    ) -> None:
        super().__init__(backbone, width, dropout, neck=neck, predict_angles=predict_angles)
        self.register_buffer("mean", Tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", Tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _normalize(self, images: Tensor) -> Tensor:
        return (images.float() / 255 - self.mean) / self.std

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor]:
        return super().forward(self._normalize(images))

    def forward_with_angles(self, images: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        return super().forward_with_angles(self._normalize(images))
