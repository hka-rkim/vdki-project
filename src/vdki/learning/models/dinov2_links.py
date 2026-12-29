"""Predict 2D keypoints and 3D link directions with DINOv2 and classify the pose from both."""

from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn.functional import affine_grid, grid_sample, normalize

from vdki.dataset.labels import LABEL_TO_ID, SEMANTIC_KEYPOINTS

from .dinov2 import DinoFeatures
from .link_geometry import joint_geometry

LINK_COUNT = 3
GEOMETRY_WIDTH = 3 * LINK_COUNT + 2 * 3 + 2  # directions, bisectors, bend cosines
WRIST_INDEX = SEMANTIC_KEYPOINTS.index("wrist")
WRIST_VIEW_SCALE = 0.3  # side of the wrist view relative to the robot crop
WRIST_VIEW_SIZE = 336
MAP_WIDTH = 128
HIDDEN_WIDTH = 512


class LinkPrediction(NamedTuple):
    elbow: Tensor
    wrist: Tensor
    links: Tensor  # unit vectors, (B, 3, 3)
    keypoints: Tensor  # relative to the crop, (B, 5, 2)
    heatmaps: Tensor  # logits, (B, 5, H, W)


def expected_position(probabilities: Tensor) -> Tensor:
    """Mean xy position of (B, K, H, W) probability maps, relative to the image."""
    height, width = probabilities.shape[-2:]
    ys = (torch.arange(height, device=probabilities.device) + 0.5) / height
    xs = (torch.arange(width, device=probabilities.device) + 0.5) / width
    return torch.stack((probabilities.sum(dim=2) @ xs, probabilities.sum(dim=3) @ ys), dim=-1)


def crop_view(images: Tensor, centers: Tensor, scale: float, size: int) -> Tensor:
    """Cut a square view of relative side `scale` around relative centers (B, 2) and resize it."""
    theta = torch.zeros(len(images), 2, 3, device=images.device)
    theta[:, 0, 0] = theta[:, 1, 1] = scale
    theta[:, :, 2] = 2 * centers - 1
    grid = affine_grid(theta, [len(images), images.shape[1], size, size], align_corners=False)
    return grid_sample(images, grid, align_corners=False)


class DinoLinkModel(nn.Module):
    mean: Tensor
    std: Tensor

    def __init__(
        self, dropout: float, pretrained: bool, unfreeze_blocks: int | None = None, wrist_view: bool = False
    ) -> None:
        super().__init__()
        self.backbone = DinoFeatures(pretrained, unfreeze_blocks=unfreeze_blocks)
        width = int(self.backbone.encoder.config.hidden_size)
        self.decoder = nn.Sequential(
            nn.Conv2d(width, 2 * MAP_WIDTH, kernel_size=1),
            nn.GroupNorm(8, 2 * MAP_WIDTH),
            nn.GELU(),
            nn.ConvTranspose2d(2 * MAP_WIDTH, MAP_WIDTH, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, MAP_WIDTH),
            nn.GELU(),
            nn.Conv2d(MAP_WIDTH, MAP_WIDTH, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.heatmap_head = nn.Conv2d(MAP_WIDTH, len(SEMANTIC_KEYPOINTS), kernel_size=1)
        self.wrist_neck = nn.Sequential(nn.LayerNorm(2 * width), nn.Linear(2 * width, width)) if wrist_view else None
        inputs = width + len(SEMANTIC_KEYPOINTS) * (MAP_WIDTH + 2) + (width if wrist_view else 0)
        self.trunk = nn.Sequential(
            nn.LayerNorm(inputs), nn.Linear(inputs, HIDDEN_WIDTH), nn.GELU(), nn.Dropout(dropout)
        )
        self.link_head = nn.Linear(HIDDEN_WIDTH, 3 * LINK_COUNT)
        self.class_head = nn.Sequential(
            nn.Linear(HIDDEN_WIDTH + GEOMETRY_WIDTH, HIDDEN_WIDTH // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(HIDDEN_WIDTH // 2, 2 * len(LABEL_TO_ID)),
        )
        self.register_buffer("mean", Tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", Tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, images: Tensor, wrist_centers: Tensor | None = None) -> LinkPrediction:
        """`wrist_centers` places the wrist view during training. By default the predicted wrist is used."""
        images = (images.float() / 255 - self.mean) / self.std
        cls_token, patches = self.backbone.tokens(images)
        maps = self.decoder(patches)
        heatmaps = self.heatmap_head(maps).float()
        probabilities = heatmaps.flatten(2).softmax(dim=-1).view_as(heatmaps)
        keypoints = expected_position(probabilities)
        joints = torch.einsum("bkhw,bchw->bkc", probabilities, maps.float())
        features = [cls_token, joints.flatten(1), 2 * keypoints.flatten(1) - 1]
        if self.wrist_neck is not None:
            centers = keypoints[:, WRIST_INDEX].detach() if wrist_centers is None else wrist_centers
            view = crop_view(images, centers.clamp(0, 1), WRIST_VIEW_SCALE, WRIST_VIEW_SIZE)
            view_token, view_patches = self.backbone.tokens(view)
            features.append(self.wrist_neck(torch.cat((view_token, view_patches.mean(dim=(2, 3))), dim=1)))
        hidden = self.trunk(torch.cat(features, dim=1))
        links = normalize(self.link_head(hidden).float().unflatten(1, (LINK_COUNT, 3)), dim=-1)
        bisectors, cosines = joint_geometry(links)
        logits = self.class_head(torch.cat((hidden, links.flatten(1), bisectors.flatten(1), cosines), dim=1))
        elbow, wrist = logits.chunk(2, dim=1)
        return LinkPrediction(elbow, wrist, links, keypoints, heatmaps)
