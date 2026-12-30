"""Local plots and validation for saved pose experiments."""

import csv
from pathlib import Path

import numpy as np
import torch
from matplotlib.figure import Figure
from omegaconf import OmegaConf
from torch import Tensor
from torch.utils.data import DataLoader
from torchmetrics.functional.classification import multiclass_confusion_matrix

from vdki.dataset.labels import ID_TO_LABEL

from .models.dinov2_keypoints import DinoKeypointModel
from .training.config import TrainingConfig
from .training.data import load_samples, read_splits
from .training.link_module import LinkPoseClassifier
from .training.module import PoseClassifier


def plot_training_curves(run: Path) -> Figure:
    with (run / "csv/metrics.csv").open() as file:
        rows = list(csv.DictReader(file))
    figure = Figure(figsize=(10, 4), layout="constrained")
    for axis, metric, title in zip(figure.subplots(1, 2), ("loss", "pose_acc"), ("Loss", "Pose accuracy"), strict=True):
        for split in ("train", "val"):
            key = f"{split}/{metric}"
            points = [(int(r["epoch"]) + 1, float(r[key])) for r in rows if r[key]]
            axis.plot([x for x, _ in points], [y for _, y in points], label=split)
        axis.set(xlabel="Epoch", title=title)
        axis.legend()
    return figure


@torch.inference_mode()
def validate_checkpoint(run: Path) -> tuple[Tensor, Tensor]:
    """Return labels and predictions in [elbow, wrist] order for the best epoch."""
    checkpoint = torch.load(run / "checkpoints/best.ckpt", map_location="cpu", weights_only=True)
    config = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(TrainingConfig), checkpoint["hyper_parameters"]))
    if not isinstance(config, TrainingConfig):
        raise ValueError("Invalid checkpoint configuration")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = (
        LinkPoseClassifier(config, initialize=False)
        if config.model.name == "dinov2_links"
        else PoseClassifier(config, initialize=False)
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    samples = read_splits(config.dataset.run, manifest=config.dataset.manifest)["val"]
    data = load_samples(samples, config)
    predictions = []
    mixed = device.type == "cuda" and torch.cuda.is_bf16_supported()
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=mixed):
        for batch in DataLoader(data, batch_size=config.batch_size):
            match batch:
                case (images, keypoints, _) if isinstance(model.model, DinoKeypointModel):
                    elbow, wrist = model(images.to(device), keypoints.to(device))
                case (inputs, *_):
                    elbow, wrist = model(inputs.to(device))
                case _:
                    raise ValueError(f"Expected non-empty batch, got {len(batch)}")
            predictions.append(torch.stack([elbow.argmax(1), wrist.argmax(1)], dim=1).cpu())
    return data.tensors[-1], torch.cat(predictions)


def plot_confusion_matrices(labels: Tensor, predictions: Tensor) -> Figure:
    figure = Figure(figsize=(9, 4), layout="constrained")
    names = list(ID_TO_LABEL.values())
    for joint, axis in enumerate(figure.subplots(1, 2)):
        counts = multiclass_confusion_matrix(predictions[:, joint], labels[:, joint], num_classes=len(names))
        axis.imshow(counts, cmap="Blues", vmin=0)
        axis.set_xticks(range(len(names)), names)
        axis.set_yticks(range(len(names)), names)
        axis.set(title=("Elbow", "Wrist")[joint], xlabel="Prediction", ylabel="Ground truth")
        for (row, col), count in np.ndenumerate(counts.numpy()):
            axis.text(
                col, row, str(count), ha="center", va="center", color="white" if count > counts.max() / 2 else "black"
            )
    return figure
