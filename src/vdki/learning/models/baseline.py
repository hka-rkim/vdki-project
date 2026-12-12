from torch import Tensor, nn

from vdki.dataset.labels import LABEL_TO_ID


class BaselineCNN(nn.Module):
    """Shared RGB features with independent elbow and wrist logits."""

    def __init__(self, channels: list[int], dropout: float) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        inputs = 3
        for width in channels:
            layers.extend(
                [
                    nn.Conv2d(inputs, width, 3, padding=1, bias=False),
                    nn.BatchNorm2d(width),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                ]
            )
            inputs = width
        self.backbone = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout))
        self.elbow_head = nn.Linear(channels[-1], len(LABEL_TO_ID))
        self.wrist_head = nn.Linear(channels[-1], len(LABEL_TO_ID))

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor]:
        features = self.backbone(images)
        return self.elbow_head(features), self.wrist_head(features)
