from torch import nn

from vdki.dataset.labels import SEMANTIC_KEYPOINTS

from .pose import TwoHeadModel


class KeypointMLP(TwoHeadModel):
    """Classify a flattened, centered set of five 2D joint coordinates."""

    def __init__(self, channels: list[int], dropout: float) -> None:
        layers: list[nn.Module] = []
        width = 2 * len(SEMANTIC_KEYPOINTS)
        for hidden in channels:
            layers.extend([nn.Linear(width, hidden), nn.BatchNorm1d(hidden), nn.ReLU()])
            width = hidden
        super().__init__(nn.Sequential(*layers), width, dropout)
