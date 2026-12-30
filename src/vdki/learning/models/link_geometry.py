"""Label rule of `vdki.dataset.labels` for batches of predicted link directions."""

import torch
from torch import Tensor
from torch.nn.functional import normalize

from vdki.dataset.labels import LABEL_TO_ID, NEUTRAL_MAX_DEG


def joint_geometry(links: Tensor) -> tuple[Tensor, Tensor]:
    """Unit bisectors (B, 2, 3) and bend cosines (B, 2) of elbow and wrist from links (B, 3, 3)."""
    before, after = links[:, :2], links[:, 1:]
    return normalize(before - after, dim=-1), (before * after).sum(dim=-1)


def classify_links(links: Tensor) -> Tensor:
    """Apply the bisector rule. Returns class ids of shape (B, 2) in [elbow, wrist] order."""
    bisectors, cosines = joint_geometry(links)
    pitch = torch.rad2deg(torch.asin(bisectors[..., 2].clamp(-1, 1)))
    bend = torch.rad2deg(torch.acos(cosines.clamp(-1, 1)))
    labels = torch.full_like(pitch, LABEL_TO_ID["none"], dtype=torch.long)
    labels[pitch > NEUTRAL_MAX_DEG] = LABEL_TO_ID["up"]
    labels[pitch < -NEUTRAL_MAX_DEG] = LABEL_TO_ID["down"]
    labels[bend <= NEUTRAL_MAX_DEG] = LABEL_TO_ID["none"]
    return labels
