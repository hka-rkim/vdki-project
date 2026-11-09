"""Daten laden: Split-CSV -> numpy-Arrays -> tf.data.Dataset.

Bei unserer Datenmenge (einige hundert bis wenige tausend Bilder à 128x128) passt alles
bequem in den Arbeitsspeicher. Das ist einfacher und schneller als ein Streaming-Loader.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from robotpose.data.preprocess import read_image
from robotpose.data.split import read_split_csv


def load_split_arrays(csv_path: str | Path, grayscale: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Liest alle Bilder einer Split-CSV -> X (N,H,W,C) uint8, y (N,) int64.

    Die Bilder in data/processed haben bereits dieselbe Größe (siehe preprocess_folder).
    """
    paths, y = read_split_csv(csv_path)
    if not paths:
        raise ValueError(f"Keine Einträge in {csv_path}")
    imgs = []
    for p in paths:
        img = read_image(p)
        if grayscale:
            import cv2
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)[:, :, np.newaxis]
        imgs.append(img)
    shapes = {im.shape for im in imgs}
    if len(shapes) != 1:
        raise ValueError(f"Bilder haben unterschiedliche Größen {shapes} - erst preprocess_folder ausführen.")
    return np.stack(imgs), y


def make_tf_dataset(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool, seed: int = 42):
    """Erzeugt ein gebatchtes tf.data.Dataset (uint8-Bilder, int-Labels)."""
    import tensorflow as tf

    ds = tf.data.Dataset.from_tensor_slices((x, y))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(x), seed=seed, reshuffle_each_iteration=True)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def class_weights_from_labels(y: np.ndarray, n_classes: int) -> dict[int, float]:
    """Gewichte für unausgewogene Klassen (seltene Klasse zählt im Loss mehr)."""
    counts = np.bincount(y, minlength=n_classes).astype(float)
    counts[counts == 0] = 1.0
    weights = len(y) / (n_classes * counts)
    return {i: float(w) for i, w in enumerate(weights)}
