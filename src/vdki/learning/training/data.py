"""Load RGB crops or ground-truth 2D coordinates from the same manifest splits."""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset, TensorDataset
from torchvision.transforms import v2

from vdki import dataset
from vdki.dataset.labels import ID_TO_LABEL, SEMANTIC_KEYPOINTS

from .config import DatasetConfig, TrainingConfig

AUGMENT_FLIP_PROB = 0.5
AUGMENT_CROP_SCALE = (0.8, 1.0)
AUGMENT_CROP_RATIO = (0.9, 1.1)
AUGMENT_COLOR_JITTER = 0.25
AUGMENT_HUE_JITTER = 0.05
AUGMENT_ERASE_PROB = 0.15
AUGMENT_ERASE_SCALE = (0.02, 0.1)


@dataclass(frozen=True)
class Sample:
    path: Path
    box: tuple[int, int, int, int]
    elbow: int
    wrist: int
    points: list[list[float]]


def read_splits(run: str) -> dict[str, list[Sample]]:
    splits: dict[str, list[Sample]] = {"train": [], "val": []}
    robots: dict[str, str] = {}
    with (dataset.photo_dir(run) / "manifest.jsonl").open() as manifest:
        for line in manifest:
            row = json.loads(line)
            split = row["split"]
            if robots.setdefault(row["robot"], split) != split:
                raise ValueError(f"Robot crosses splits: {row['robot']}")
            if split == "test":
                continue
            elbow, wrist = row["elbow_id"], row["wrist_id"]
            if ID_TO_LABEL[elbow] != row["elbow"] or ID_TO_LABEL[wrist] != row["wrist"]:
                raise ValueError(f"Inconsistent labels for {row['id']}")
            if "keypoints_px" in row and tuple(row["keypoint_names"]) != SEMANTIC_KEYPOINTS:
                raise ValueError(f"Unexpected keypoint order for {row['id']}")
            path = dataset.photo_dir(run) / Path(row["image_path"]).name
            splits[split].append(Sample(path, tuple(row["bbox_xyxy"]), elbow, wrist, row.get("keypoints_px", [])))
    return splits


def load_crops(samples: list[Sample], config: DatasetConfig) -> Tensor:
    """Square crop around the robot in pixel coordinates. PIL pads outside the image with black."""

    def crop(sample: Sample) -> Tensor:
        x1, y1, x2, y2 = sample.box
        side = round(max(x2 - x1, y2 - y1) * (1 + 2 * config.margin))
        left, top = (x1 + x2 - side) // 2, (y1 + y2 - side) // 2
        with Image.open(sample.path) as image:
            region = image.crop((left, top, left + side, top + side)).convert("RGB")
            resized = region.resize((config.size, config.size), Image.Resampling.BILINEAR)
        return torch.from_numpy(np.array(resized))

    with ThreadPoolExecutor(max_workers=8) as pool:
        images = torch.stack(list(pool.map(crop, samples))).permute(0, 3, 1, 2)
    return images


def normalized_keypoints(samples: list[Sample]) -> Tensor:
    """Center pixel coordinates and divide by the largest span, keeping image y pointing down."""
    points = torch.tensor([sample.points for sample in samples], dtype=torch.float32)
    if points.shape[1:] != (len(SEMANTIC_KEYPOINTS), 2) or not torch.isfinite(points).all():
        raise ValueError("Expected five finite xy pairs per sample")
    span = (points.amax(dim=1) - points.amin(dim=1)).amax(dim=1)
    if (span <= 0).any():
        raise ValueError("Cannot normalize coincident keypoints")
    return ((points - points.mean(dim=1, keepdim=True)) / span[:, None, None]).flatten(1)


def load_samples(samples: list[Sample], config: TrainingConfig) -> TensorDataset:
    inputs = (
        normalized_keypoints(samples) if config.model.name == "keypoint_mlp" else load_crops(samples, config.dataset)
    )
    labels = torch.tensor([(sample.elbow, sample.wrist) for sample in samples])
    return TensorDataset(inputs, labels)


class AugmentedImageDataset(Dataset[tuple[Tensor, Tensor]]):
    """Apply label-preserving image augmentations on preloaded uint8 crops."""

    def __init__(self, base: TensorDataset, size: int) -> None:
        self.images, self.labels = base.tensors
        self.transform = v2.Compose(
            [
                v2.RandomHorizontalFlip(p=AUGMENT_FLIP_PROB),
                v2.RandomResizedCrop(size, scale=AUGMENT_CROP_SCALE, ratio=AUGMENT_CROP_RATIO, antialias=True),
                v2.ColorJitter(
                    brightness=AUGMENT_COLOR_JITTER,
                    contrast=AUGMENT_COLOR_JITTER,
                    saturation=AUGMENT_COLOR_JITTER,
                    hue=AUGMENT_HUE_JITTER,
                ),
                v2.RandomErasing(p=AUGMENT_ERASE_PROB, scale=AUGMENT_ERASE_SCALE),
            ]
        )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        return self.transform(self.images[index]), self.labels[index]
