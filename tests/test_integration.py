"""Teil 3: Pipeline mit synthetischem Video (bewegter grüner Marker) ohne CNN testen; Tracker-Funktionen."""
import cv2
import numpy as np
import pytest

from robotpose.integration.pipeline import IntegratedRecognizer, run_on_video
from robotpose.motion import classifiers as clf
from robotpose.motion.features import FEATURE_NAMES
from robotpose.motion.tracking import (ColorMarkerTracker, extract_trajectory, interpolate_missing,
                                       load_trajectory_csv, save_trajectory_csv)
from robotpose.synthetic import synth_trajectory_dataset_arrays


def _write_marker_video(path, points, size=(320, 240), fps=30.0):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    assert w.isOpened()
    for x, y in points:
        frame = np.full((size[1], size[0], 3), 40, dtype=np.uint8)
        cv2.circle(frame, (int(x), int(y)), 8, (0, 255, 0), -1)  # grüner Marker (BGR)
        w.write(frame)
    w.release()


def test_interpolate_missing():
    pts = np.array([[np.nan, np.nan], [1, 10], [np.nan, np.nan], [3, 30], [np.nan, np.nan]], dtype=float)
    out = interpolate_missing(pts)
    assert np.allclose(out, [[1, 10], [1, 10], [2, 20], [3, 30], [3, 30]])


def test_trajectory_csv_roundtrip(tmp_path):
    pts = np.array([[1.5, 2.5], [3.0, 4.0]])
    save_trajectory_csv(pts, 25.0, tmp_path / "t.csv", label="linear", source="x")
    p2, fps, label = load_trajectory_csv(tmp_path / "t.csv")
    assert np.allclose(p2, pts) and fps == 25.0 and label == "linear"


def test_color_tracker_on_synthetic_video(tmp_path):
    t = np.linspace(0, 1, 40)
    truth = np.column_stack([40 + 240 * t, 60 + 100 * t])
    video = tmp_path / "lin.mp4"
    _write_marker_video(video, truth)
    tracker = ColorMarkerTracker((40, 80, 80), (85, 255, 255))
    pts, fps = extract_trajectory(video, tracker)
    assert len(pts) == 40 and fps == pytest.approx(30.0)
    assert np.abs(pts - truth).max() < 3.0  # Kompression + Rundung


def test_integrated_recognizer_motion_only(tmp_path):
    X, y = synth_trajectory_dataset_arrays(n_per_class=20, seed=5)
    sc = clf.StandardScaler().fit(X)
    model = clf.KNN(k=3).fit(sc.transform(X), y)
    bundle = clf.MotionModelBundle(model, sc, FEATURE_NAMES, ["ptp", "linear", "zirkular", "sonstiges"])

    t = np.linspace(0, 1, 60)
    s = t * t * (3 - 2 * t)
    truth = np.column_stack([30 + 260 * s, 200 - 150 * s])
    video = tmp_path / "lin.mp4"
    _write_marker_video(video, truth)

    rec = IntegratedRecognizer(pose=None, motion=bundle, tracker=ColorMarkerTracker((40, 80, 80), (85, 255, 255)),
                               window_seconds=2.0, fps=30.0)
    n = run_on_video(rec, str(video), out_path=tmp_path / "out.mp4", show=False)
    assert n == 60
    assert (tmp_path / "out.mp4").exists()
    _, motion = rec.process(np.full((240, 320, 3), 40, dtype=np.uint8))
    assert motion is not None and motion.label in bundle.classes
    assert motion.label == "linear", motion.label
    frame = rec.annotate(np.zeros((240, 320, 3), dtype=np.uint8))
    assert frame.any()  # etwas wurde gezeichnet
