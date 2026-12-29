"""Losses shared by the pose classifiers."""

import torch
from torch import Tensor
from torch.nn.functional import cross_entropy

HEATMAP_SIGMA = 0.02  # relative to the crop


def classification_loss(
    logits: Tensor,
    targets: Tensor,
    *,
    smoothing: float,
    gamma: float,
    weight: Tensor | None = None,
) -> Tensor:
    if gamma <= 0:
        return cross_entropy(logits, targets, weight=weight, label_smoothing=smoothing)
    ce = cross_entropy(logits, targets, weight=weight, reduction="none", label_smoothing=smoothing)
    pt = torch.exp(-cross_entropy(logits, targets, reduction="none"))
    return (((1.0 - pt) ** gamma) * ce).mean()


def keypoint_loss(heatmaps: Tensor, predicted: Tensor, target: Tensor) -> Tensor:
    """Heatmap cross entropy against a Gaussian plus L1 distance, ignoring points outside the crop."""
    height, width = heatmaps.shape[-2:]
    ys = (torch.arange(height, device=heatmaps.device) + 0.5) / height
    xs = (torch.arange(width, device=heatmaps.device) + 0.5) / width
    squared = (xs - target[..., None, None, 0]) ** 2 + (ys[:, None] - target[..., None, None, 1]) ** 2
    gaussian = (-squared / (2 * HEATMAP_SIGMA**2)).flatten(2).softmax(dim=-1)
    log_probabilities = heatmaps.flatten(2).log_softmax(dim=-1)
    divergence = (gaussian * (gaussian.clamp_min(1e-12).log() - log_probabilities)).sum(dim=-1)
    distance = (predicted - target).abs().sum(dim=-1)
    visible = ((target >= 0) & (target <= 1)).all(dim=-1)
    return ((0.1 * divergence + distance) * visible).sum() / visible.sum().clamp_min(1)


def link_loss(predicted: Tensor, target: Tensor) -> Tensor:
    """Mean distance between unit vectors. For small errors this is the angle in radians."""
    return ((predicted - target).square().sum(dim=-1) + 1e-8).sqrt().mean()
