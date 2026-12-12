"""Cache small RGB crops as bytes in RAM, keeping test images unopened."""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import TensorDataset

from vdki import dataset
from vdki.dataset.labels import ID_TO_LABEL

from .config import DatasetConfig


@dataclass(frozen=True)
class Sample:
    path: Path
    box: tuple[int, int, int, int]
    elbow: int
    wrist: int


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
            path = dataset.photo_dir(run) / Path(row["image_path"]).name
            splits[split].append(Sample(path, tuple(row["bbox_xyxy"]), elbow, wrist))
    return splits


def load_crops(samples: list[Sample], config: DatasetConfig) -> TensorDataset:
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
    labels = torch.tensor([(sample.elbow, sample.wrist) for sample in samples])
    return TensorDataset(images, labels)
