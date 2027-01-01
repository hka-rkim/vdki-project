"""Load RGB crops or ground-truth 2D coordinates from the same manifest splits."""

import json
import tempfile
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


ANGLE_KEYS = ("upper_pitch_deg", "forearm_pitch_deg", "flange_pitch_deg", "elbow_bend_deg", "wrist_bend_deg")
ANGLE_SCALES = (90.0, 90.0, 90.0, 180.0, 180.0)


@dataclass(frozen=True)
class Sample:
    path: Path
    box: tuple[int, int, int, int]
    elbow: int
    wrist: int
    points: list[list[float]]
    angles: tuple[float, ...] = ()
    viewport_run: str = ""
    directions: list[list[float]] | None = None


def read_splits(
    run: str,
    extra_train_runs: list[str] | None = None,
    manifest: str = "manifest.jsonl",
) -> dict[str, list[Sample]]:
    splits: dict[str, list[Sample]] = {"train": [], "val": []}
    robots: dict[str, str] = {}

    def _read_manifest(photo_run: str, *, train_only: bool) -> None:
        with (dataset.photo_dir(photo_run) / manifest).open() as manifest_file:
            for line in manifest_file:
                row = json.loads(line)
                split = row["split"]
                if robots.setdefault(row["robot"], split) != split:
                    raise ValueError(f"Robot crosses splits: {row['robot']}")
                if split == "test" or (train_only and split != "train"):
                    continue
                elbow, wrist = row["elbow_id"], row["wrist_id"]
                if ID_TO_LABEL[elbow] != row["elbow"] or ID_TO_LABEL[wrist] != row["wrist"]:
                    raise ValueError(f"Inconsistent labels for {row['id']}")
                if "keypoints_px" in row and tuple(row["keypoint_names"]) != SEMANTIC_KEYPOINTS:
                    raise ValueError(f"Unexpected keypoint order for {row['id']}")
                image_path = Path(row["image_path"])
                source = image_path.parent.name if photo_run == "synthetic" else photo_run
                path = dataset.photo_dir(source) / image_path.name
                raw_angles = row.get("angles")
                angles = (
                    tuple(float(raw_angles[key]) / scale for key, scale in zip(ANGLE_KEYS, ANGLE_SCALES, strict=True))
                    if isinstance(raw_angles, dict)
                    else ()
                )
                splits[split].append(
                    Sample(
                        path,
                        tuple(row["bbox_xyxy"]),
                        elbow,
                        wrist,
                        row.get("keypoints_px", []),
                        angles,
                        viewport_run=Path(row["viewport_rgb_path"]).parent.name,
                    )
                )

    _read_manifest(run, train_only=False)
    for extra in extra_train_runs or ():
        _read_manifest(extra, train_only=True)
    return splits


def crop_square(sample: Sample, margin: float) -> tuple[int, int, int]:
    """Left, top and side length of the square crop around the robot in pixels."""
    x1, y1, x2, y2 = sample.box
    side = round(max(x2 - x1, y2 - y1) * (1 + 2 * margin))
    return (x1 + x2 - side) // 2, (y1 + y2 - side) // 2, side


def load_crops(samples: list[Sample], config: DatasetConfig) -> Tensor:
    """Square crop around the robot in pixel coordinates. PIL pads outside the image with black."""

    def crop(sample: Sample) -> Tensor:
        left, top, side = crop_square(sample, config.margin)
        with Image.open(sample.path) as image:
            region = image.crop((left, top, left + side, top + side)).convert("RGB")
            resized = region.resize((config.size, config.size), Image.Resampling.BILINEAR)
        return torch.from_numpy(np.array(resized))

    with ThreadPoolExecutor(max_workers=8) as pool:
        if config.mix_blender:
            # Back the crops with a temporary file so large pools do not exhaust RAM.
            shape = (len(samples), config.size, config.size, 3)
            with tempfile.NamedTemporaryFile(dir=dataset.DATA_DIR) as cache:
                images = torch.from_file(cache.name, shared=True, size=int(np.prod(shape)), dtype=torch.uint8).view(
                    shape
                )
                chunk = 128
                for start in range(0, len(samples), chunk):
                    batch = samples[start : start + chunk]
                    for dest, source in zip(images[start : start + len(batch)], pool.map(crop, batch), strict=True):
                        dest.copy_(source)
            return images.permute(0, 3, 1, 2)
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


def normalized_angles(samples: list[Sample]) -> Tensor:
    """Return normalized 3D pitch and bend angles in [-1, 1] / [0, 1]."""
    angles = torch.tensor([sample.angles for sample in samples], dtype=torch.float32)
    if angles.shape[1:] != (len(ANGLE_KEYS),) or not torch.isfinite(angles).all():
        raise ValueError("Expected five finite normalized 3D angles per sample")
    return angles


def compute_class_weights(samples: list[Sample]) -> tuple[Tensor, Tensor]:
    """Compute inverse-frequency class weights normalized to mean 1 for elbow and wrist."""
    num_classes = len(ID_TO_LABEL)
    elbow_counts = torch.bincount(torch.tensor([s.elbow for s in samples]), minlength=num_classes).float()
    wrist_counts = torch.bincount(torch.tensor([s.wrist for s in samples]), minlength=num_classes).float()
    if (elbow_counts == 0).any() or (wrist_counts == 0).any():
        raise ValueError("Cannot compute class weights when a class has zero samples")
    n = float(len(samples))
    return n / (num_classes * elbow_counts), n / (num_classes * wrist_counts)


def load_samples(samples: list[Sample], config: TrainingConfig) -> TensorDataset:
    labels = torch.tensor([(sample.elbow, sample.wrist) for sample in samples])
    if config.model.name == "keypoint_mlp":
        return TensorDataset(normalized_keypoints(samples), labels)
    if config.model.name == "dinov2_links":
        from .link_data import load_link_samples

        return load_link_samples(samples, config.dataset)
    images = load_crops(samples, config.dataset)
    if config.model.name == "dinov2_keypoints":
        return TensorDataset(images, normalized_keypoints(samples), labels)
    if config.angle_loss_weight > 0:
        return TensorDataset(images, normalized_angles(samples), labels)
    return TensorDataset(images, labels)


class AugmentedImageDataset(Dataset[tuple[Tensor, ...]]):
    """Apply label-preserving image augmentations on preloaded uint8 crops."""

    def __init__(self, base: TensorDataset, size: int, *, flip_extra: bool = False) -> None:
        self.extra: Tensor | None
        self.flip_extra = flip_extra
        match base.tensors:
            case (images, extra, labels):
                self.images, self.extra, self.labels = images, extra, labels
            case (images, labels):
                self.images, self.extra, self.labels = images, None, labels
            case _:
                raise ValueError(f"Expected 2 or 3 tensors in dataset, got {len(base.tensors)}")
        self.transform = v2.Compose(
            [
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

    def __getitem__(self, index: int) -> tuple[Tensor, ...]:
        image = self.images[index]
        flip = bool(torch.rand(1).item() < AUGMENT_FLIP_PROB)
        if flip:
            image = v2.functional.horizontal_flip(image)
        image = self.transform(image)
        if self.extra is None:
            return image, self.labels[index]
        extra = self.extra[index].clone()
        if flip and self.flip_extra:
            extra[0::2] = -extra[0::2]
        return image, extra, self.labels[index]
