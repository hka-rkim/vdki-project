import numpy as np
import pytest

from robotpose.motion import classifiers as clf
from robotpose.synthetic import synth_trajectory_dataset_arrays


def blobs(rng, n=60, k=3, d=4, spread=0.6):
    centers = rng.normal(0, 4, (k, d))
    X = np.vstack([centers[c] + rng.normal(0, spread, (n, d)) for c in range(k)])
    y = np.repeat(np.arange(k), n)
    perm = rng.permutation(len(y))
    return X[perm], y[perm]


@pytest.mark.parametrize("factory", [
    lambda: clf.KNN(k=3),
    lambda: clf.KNN(k=5, weighted=True, metric="manhattan"),
    lambda: clf.GaussianNaiveBayes(),
    lambda: clf.DecisionTree(max_depth=6),
    lambda: clf.DecisionTree(max_depth=6, criterion="entropy"),
    lambda: clf.Perceptron(lr=0.05, epochs=100),
    lambda: clf.MLP(hidden=(12,), epochs=200, lr=0.05),
    lambda: clf.MLP(hidden=(8, 8), epochs=200, lr=0.05, activation="relu"),
])
def test_classifier_separates_blobs(rng, factory):
    X, y = blobs(rng)
    n_train = 120
    sc = clf.StandardScaler().fit(X[:n_train])
    model = factory().fit(sc.transform(X[:n_train]), y[:n_train])
    acc = clf.accuracy(y[n_train:], model.predict(sc.transform(X[n_train:])))
    assert acc >= 0.9, f"{model}: {acc}"
    proba = model.predict_proba(sc.transform(X[:5]))
    assert proba.shape == (5, 3) and np.allclose(proba.sum(axis=1), 1.0)


def test_scaler():
    X = np.array([[1.0, 10.0], [3.0, 10.0], [5.0, 10.0]])
    Z = clf.StandardScaler().fit_transform(X)
    assert np.allclose(Z.mean(axis=0), 0) and np.allclose(Z[:, 0].std(), 1) and np.allclose(Z[:, 1], 0)


def test_decision_tree_rules_readable(rng):
    X, y = blobs(rng, k=2, d=2)
    tree = clf.DecisionTree(max_depth=3).fit(X, y, feature_names=["f0", "f1"])
    rules = tree.print_rules(["A", "B"])
    assert "<=" in rules and "->" in rules and ("f0" in rules or "f1" in rules)


def test_perceptron_converges_on_separable(rng):
    X, y = blobs(rng, k=2, d=2, spread=0.3)
    p = clf.Perceptron(lr=0.1, epochs=200).fit(X, y)
    assert p.errors_per_epoch_[-1] == 0


def test_mlp_loss_decreases(rng):
    X, y = blobs(rng)
    m = clf.MLP(hidden=(10,), epochs=100, lr=0.05).fit(clf.StandardScaler().fit_transform(X), y)
    assert m.loss_history_[-1] < m.loss_history_[0]


def test_cross_validate_and_compare(rng):
    X, y = synth_trajectory_dataset_arrays(n_per_class=15, seed=2)
    res = clf.cross_validate(lambda: clf.KNN(k=3), X, y, k=3)
    assert 0 <= res["mean_accuracy"] <= 1 and res["confusion"].sum() == len(y)
    rows = clf.compare_classifiers(X, y, k=3)
    assert rows[0]["mean_accuracy"] >= rows[-1]["mean_accuracy"]
    assert rows[0]["mean_accuracy"] > 0.6, rows  # synthetische Bahnen müssen grob trennbar sein


def test_bundle_roundtrip(tmp_path, rng):
    X, y = blobs(rng, k=4)
    sc = clf.StandardScaler().fit(X)
    model = clf.GaussianNaiveBayes().fit(sc.transform(X), y)
    bundle = clf.MotionModelBundle(model, sc, [f"f{i}" for i in range(4)], ["ptp", "linear", "zirkular", "sonstiges"])
    bundle.save(tmp_path / "m.pkl")
    loaded = clf.MotionModelBundle.load(tmp_path / "m.pkl")
    label, proba = loaded.predict(X[0])
    assert label in loaded.classes and proba.shape == (4,)
