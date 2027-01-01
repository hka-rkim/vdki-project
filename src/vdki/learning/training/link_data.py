"""Crops with 2D keypoints and 3D link directions as targets for the link pose model."""

import torch
from torch import Tensor
from torch.utils.data import Dataset, TensorDataset
from torchvision.transforms import v2

from vdki import dataset
from vdki.dataset.labels import SEMANTIC_KEYPOINTS

from .config import DatasetConfig
from .data import (
    AUGMENT_COLOR_JITTER,
    AUGMENT_CROP_RATIO,
    AUGMENT_CROP_SCALE,
    AUGMENT_ERASE_PROB,
    AUGMENT_ERASE_SCALE,
    AUGMENT_FLIP_PROB,
    AUGMENT_HUE_JITTER,
    Sample,
    crop_square,
    load_crops,
)


def crop_keypoints(samples: list[Sample], margin: float) -> Tensor:
    """Keypoints relative to the crop, shape (N, 5, 2), with 0 = left/top and 1 = right/bottom."""
    points = torch.tensor([sample.points for sample in samples], dtype=torch.float32)
    if points.shape[1:] != (len(SEMANTIC_KEYPOINTS), 2) or not torch.isfinite(points).all():
        raise ValueError("Expected five finite xy pairs per sample")
    squares = torch.tensor([crop_square(sample, margin) for sample in samples], dtype=torch.float32)
    return (points - squares[:, None, :2]) / squares[:, None, 2:]


def link_targets(samples: list[Sample]) -> Tensor:
    """3D link directions from the viewport metadata, shape (N, 3, 3)."""

    def directions(s: Sample) -> Tensor:
        if s.directions is not None:
            return torch.tensor(s.directions, dtype=torch.float32)
        meta = dataset.read_json(dataset.viewport_files(s.viewport_run, s.path.stem)["meta"])
        return torch.from_numpy(dataset.link_directions(meta)).float()

    return torch.stack([directions(s) for s in samples])


def load_link_samples(samples: list[Sample], config: DatasetConfig) -> TensorDataset:
    """Images, targets of shape (N, 19) = ten keypoint and nine direction values, and labels."""
    labels = torch.tensor([(sample.elbow, sample.wrist) for sample in samples])
    targets = torch.cat((crop_keypoints(samples, config.margin).flatten(1), link_targets(samples).flatten(1)), dim=1)
    return TensorDataset(load_crops(samples, config), targets, labels)


def split_targets(targets: Tensor) -> tuple[Tensor, Tensor]:
    """Undo the packing of `load_link_samples` into keypoints (B, 5, 2) and directions (B, 3, 3)."""
    count = 2 * len(SEMANTIC_KEYPOINTS)
    return targets[:, :count].unflatten(1, (-1, 2)), targets[:, count:].unflatten(1, (-1, 3))


class AugmentedLinkDataset(Dataset[tuple[Tensor, Tensor, Tensor]]):
    """Same augmentations as `AugmentedImageDataset`, applied to keypoints and directions as well."""

    def __init__(self, base: TensorDataset, size: int) -> None:
        self.images, self.targets, self.labels = base.tensors
        self.size = size
        self.appearance = v2.Compose(
            [
                v2.ColorJitter(
                    brightness=AUGMENT_COLOR_JITTER,
                    contrast=AUGMENT_COLOR_JITTER,
                    saturation=AUGMENT_COLOR_JITTER,
                    hue=AUGMENT_HUE_JITTER,
                ),
                v2.RandomErasing(p=AUGMENT_ERASE_PROB, scale=AUGMENT_ERASE_SCALE),
            ]
        )
        self.crop = v2.RandomResizedCrop(size, scale=AUGMENT_CROP_SCALE, ratio=AUGMENT_CROP_RATIO, antialias=True)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, Tensor]:
        image = self.images[index]
        points, directions = split_targets(self.targets[index : index + 1].clone())
        if torch.rand(1).item() < AUGMENT_FLIP_PROB:
            image = v2.functional.horizontal_flip(image)
            points[..., 0] = 1 - points[..., 0]
            directions[..., 0] = -directions[..., 0]
        area = self.crop.make_params([image])
        top, left, height, width = (int(area[key]) for key in ("top", "left", "height", "width"))
        image = v2.functional.resized_crop(image, top, left, height, width, [self.size, self.size], antialias=True)
        points = (points * self.size - torch.tensor([left, top])) / torch.tensor([width, height])
        target = torch.cat((points.flatten(), directions.flatten()))
        return self.appearance(image), target, self.labels[index]
