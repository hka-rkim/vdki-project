from torch import Tensor, nn

from .pose import TwoHeadModel


class BaselineCNN(TwoHeadModel):
    """Shared RGB features with independent elbow and wrist logits."""

    def __init__(self, channels: list[int], dropout: float) -> None:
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
        super().__init__(nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten()), inputs, dropout)

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor]:
        return super().forward(images.float() / 127.5 - 1)
