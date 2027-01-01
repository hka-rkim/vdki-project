"""Append eligible Blender images to the fixed synthetic training set once."""

from vdki.dataset.blender import training_photos
from vdki.dataset.synthetic import held_robots

from .config import DatasetConfig
from .data import ANGLE_SCALES, Sample


def blender_samples(held: set[str]) -> list[Sample]:
    samples = []
    for photo in training_photos(held):
        labels = photo.labels
        values = (
            labels["upper_pitch_deg"],
            labels["forearm_pitch_deg"],
            labels["flange_pitch_deg"],
            labels["elbow_bend_deg"],
            labels["wrist_bend_deg"],
        )
        angles = tuple(value / scale for value, scale in zip(values, ANGLE_SCALES, strict=True))
        samples.append(
            Sample(
                photo.path,
                photo.box,
                labels["elbow_id"],
                labels["wrist_id"],
                photo.points,
                angles,
                "blender",
                photo.links.tolist(),
            )
        )
    return samples


def add_blender(samples: list[Sample], ds: DatasetConfig) -> None:
    if ds.extra_train_runs or ds.run != "synthetic" or ds.manifest != "manifest_balanced.jsonl":
        raise ValueError("Blender requires the fixed balanced manifest and no extra runs")
    other = blender_samples(held_robots(ds.run, ds.manifest))
    if not other:
        raise ValueError("No eligible Blender images")
    print(f"Training once per epoch on {len(samples)} own images and {len(other)} Blender images", flush=True)
    samples.extend(other)
