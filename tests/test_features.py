import numpy as np
import pytest

from robotpose.motion.features import FEATURE_NAMES, fit_circle, trajectory_features, trajectory_to_vector
from robotpose.synthetic import synth_trajectory


def test_line_is_straight():
    t = np.linspace(0, 1, 60)
    pts = np.column_stack([100 + 300 * t, 50 + 100 * t])
    f = trajectory_features(pts, fps=30, smooth_window=1)
    assert f["straightness"] > 0.999
    assert f["line_residual"] < 1e-3
    assert f["heading_change_total"] < 0.05
    assert f["n_speed_peaks"] == 1


def test_circle_is_round():
    a = np.linspace(0, 1.5 * np.pi, 80)
    pts = np.column_stack([300 + 100 * np.cos(a), 300 + 100 * np.sin(a)])
    c, r, resid = fit_circle(pts)
    assert abs(r - 100) < 0.5 and np.allclose(c, [300, 300], atol=0.5) and resid < 0.1
    f = trajectory_features(pts, fps=30, smooth_window=1)
    assert f["circle_residual"] < 0.01
    assert abs(f["arc_fraction"] - 0.75) < 0.03
    assert f["heading_change_total"] > 4.0
    assert f["straightness"] < 0.6


def test_stationary_gives_finite_features():
    pts = np.tile([[50.0, 60.0]], (40, 1))
    f = trajectory_features(pts, fps=30)
    vec = trajectory_to_vector(pts)
    assert vec.shape == (len(FEATURE_NAMES),)
    assert np.all(np.isfinite(vec))
    assert f["n_speed_peaks"] == 0


def test_too_short_input():
    assert all(v == 0.0 for v in trajectory_features(np.array([[0.0, 0.0], [1.0, 1.0]])).values())
    with pytest.raises(ValueError):
        trajectory_features(np.zeros((5, 3)))


def test_synthetic_classes_are_distinguishable(rng):
    lin = trajectory_features(synth_trajectory("linear", rng, noise=0.3))
    circ = trajectory_features(synth_trajectory("zirkular", rng, noise=0.3))
    assert lin["straightness"] > circ["straightness"]
    assert circ["circle_residual"] < 0.1
