"""Modelle bauen (ohne Internet, ohne Training) + End-to-End-Smoke-Test der Trainingspipeline."""
import json
from pathlib import Path

import numpy as np
import pytest

keras = pytest.importorskip("keras")

from robotpose.config import POSE_CLASSES  # noqa: E402
from robotpose.data.preprocess import PreprocessConfig, preprocess_folder  # noqa: E402
from robotpose.data.split import collect_items, grouped_stratified_split, write_split  # noqa: E402
from robotpose.models.cnn import CNNConfig, build_cnn, count_params  # noqa: E402
from robotpose.models.transfer import TransferConfig, build_transfer_model, unfreeze_top_layers  # noqa: E402
from robotpose.synthetic import make_synthetic_image_dataset  # noqa: E402
from robotpose.training.train import load_run_model, run_training  # noqa: E402


def test_build_cnn_variants():
    for kw in ({}, {"activation": "leaky_relu", "global_pooling": True, "pool": "avg", "dropout_conv": 0.1},
               {"augmentation": "none", "batch_norm": False, "convs_per_block": 2, "input_shape": (64, 64, 1)}):
        cfg = CNNConfig(n_classes=5, conv_blocks=[8, 16], dense_units=[16], **kw)
        model = build_cnn(cfg)
        assert model.output_shape == (None, 5)
        x = np.random.randint(0, 256, (2, *cfg.input_shape), dtype=np.uint8)
        p = model.predict(x, verbose=0)
        assert p.shape == (2, 5) and np.allclose(p.sum(axis=1), 1, atol=1e-5)
        assert count_params(model)["total"] > 0


def test_build_transfer_without_weights():
    cfg = TransferConfig(base_model="MobileNetV2", input_shape=(64, 64, 1), n_classes=5, resize_to=96, weights=None,
                         dense_units=[8])
    model, base = build_transfer_model(cfg)
    assert model.output_shape == (None, 5)
    assert not base.trainable
    n = unfreeze_top_layers(base, 10)
    assert 0 < n <= 10 and base.trainable
    p = model.predict(np.zeros((1, 64, 64, 1), dtype=np.uint8), verbose=0)
    assert p.shape == (1, 5)


def test_end_to_end_training_on_synthetic(tmp_path):
    data = tmp_path / "data"
    make_synthetic_image_dataset(data / "roi", n_per_class=8, seed=0, size=64)
    cfg_pp = PreprocessConfig(image_size=(48, 48))
    preprocess_folder(data / "roi", data / "processed", cfg_pp, POSE_CLASSES)
    split = grouped_stratified_split(collect_items(data / "processed", POSE_CLASSES), (0.6, 0.2, 0.2), seed=0)
    split_dir = tmp_path / "splits" / "syn"
    write_split(split, split_dir, POSE_CLASSES)
    (split_dir / "preprocess_config.json").write_text(json.dumps(cfg_pp.to_dict()), encoding="utf-8")

    cfg = {
        "name": "pytest_smoke", "seed": 0, "notes": "test",
        "data": {"split": "syn"},
        "model": {"type": "cnn", "cnn": {"conv_blocks": [8], "dense_units": [8], "augmentation": "none"}},
        "training": {"epochs": 2, "batch_size": 8, "learning_rate": 0.01,
                     "early_stopping": {"enabled": True, "patience": 1}},
    }
    runs = tmp_path / "runs"
    metrics = run_training(cfg, runs_dir=runs, splits_dir=tmp_path / "splits", verbose=0)
    run_dir = Path(metrics["run_dir"])
    assert run_dir.parent == runs
    for f in ("config.yaml", "history.csv", "curves.png", "confusion_matrix_val.png", "confusion_matrix_test.png",
              "metrics.json", "model.keras", "labels.json", "preprocess.json", "classification_report_val.txt"):
        assert (run_dir / f).exists(), f
    assert (runs / "summary.csv").exists()
    assert 0 <= metrics["val"]["accuracy"] <= 1
    assert metrics["history_info"]["epochs_trained"] <= 2

    model, labels, pp = load_run_model(run_dir)
    assert labels["classes"] == POSE_CLASSES and tuple(pp["image_size"]) == (48, 48)
    assert model.predict(np.zeros((1, 48, 48, 3), dtype=np.uint8), verbose=0).shape == (1, 5)
