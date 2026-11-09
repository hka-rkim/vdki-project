"""EIGENE Klassifikationsverfahren aus der Vorlesung - in reinem numpy (Aufgabe 2.3).

Die Aufgabe verlangt für Teil 2 ausdrücklich "eigene Verfahren (aus Vorlesung, selbst zusammengebaut
und parametriert)". Deshalb werden hier KEINE scikit-learn-Klassifikatoren benutzt, sondern:

    KNN                  Kap. 8  Nearest Neighbour       - "Was sagen die k ähnlichsten Beispiele?"
    GaussianNaiveBayes   Kap. 6  Bayes                   - Wahrscheinlichkeitsmodell je Klasse (Normalverteilung je Merkmal)
    DecisionTree         Kap. 7  Decision Tree           - Ja/Nein-Fragen an die Merkmale (CART, Gini/Entropie)
    Perceptron           Kap. 9  Perzeptron              - lineare Trennung, Rosenblatt-Lernregel (One-vs-Rest)
    MLP                  Kap. 10/11 Neuronale Netze + Backpropagation - kleines Netz, Gradientenabstieg von Hand

Alle haben dieselbe Schnittstelle:  fit(X, y) -> self,  predict(X) -> Labels,  predict_proba(X) -> (n, k)
X: (n_samples, n_features) float,  y: (n_samples,) int (0..k-1).

Merke: Abstandsbasierte Verfahren (KNN, Perzeptron, MLP) brauchen SKALIERTE Merkmale -> StandardScaler.
Baum und Naive Bayes sind skalierungsunabhängig.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np


# =============================================================================
# Hilfsklassen
# =============================================================================
class StandardScaler:
    """z = (x - Mittelwert) / Standardabweichung  (je Merkmal, aus Trainingsdaten geschätzt)."""

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "StandardScaler":
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None:
            raise RuntimeError("Scaler ist nicht gefittet.")
        return (np.asarray(X, dtype=float) - self.mean_) / self.scale_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


class BaseClassifier:
    name = "base"

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BaseClassifier":
        raise NotImplementedError

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)

    def get_params(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if not k.endswith("_")}

    def __repr__(self) -> str:
        params = ", ".join(f"{k}={v}" for k, v in self.get_params().items())
        return f"{self.__class__.__name__}({params})"


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _one_hot(y: np.ndarray, k: int) -> np.ndarray:
    out = np.zeros((len(y), k))
    out[np.arange(len(y)), y] = 1.0
    return out


# =============================================================================
# Kap. 8: k-Nearest-Neighbour
# =============================================================================
class KNN(BaseClassifier):
    """k nächste Nachbarn. Kein 'Lernen' - das Training wird nur gespeichert (lazy learner).

    k klein  -> flexibel, aber rauschempfindlich (k=1 lernt jeden Ausreißer auswendig)
    k groß   -> glatter, aber kleine Klassen gehen unter. Faustregel: k ungerade, k ~ sqrt(n) als Start.
    weighted -> nähere Nachbarn zählen mehr (1/Abstand).
    """
    name = "knn"

    def __init__(self, k: int = 3, metric: str = "euclidean", weighted: bool = False) -> None:
        self.k = k
        self.metric = metric
        self.weighted = weighted

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KNN":
        self.X_ = np.asarray(X, dtype=float)
        self.y_ = np.asarray(y, dtype=int)
        self.n_classes_ = int(self.y_.max()) + 1
        return self

    def _distances(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        diff = X[:, None, :] - self.X_[None, :, :]
        if self.metric == "manhattan":
            return np.abs(diff).sum(axis=2)
        return np.sqrt((diff ** 2).sum(axis=2))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        d = self._distances(X)
        k = min(self.k, len(self.X_))
        idx = np.argsort(d, axis=1)[:, :k]
        votes = np.zeros((len(X), self.n_classes_))
        for i in range(len(X)):
            w = 1.0 / (d[i, idx[i]] + 1e-9) if self.weighted else np.ones(k)
            np.add.at(votes[i], self.y_[idx[i]], w)
        return votes / votes.sum(axis=1, keepdims=True)


# =============================================================================
# Kap. 6: Naive Bayes (Gauß)
# =============================================================================
class GaussianNaiveBayes(BaseClassifier):
    """P(Klasse | Merkmale) ∝ P(Klasse) · Π P(Merkmal_i | Klasse)  mit Normalverteilung je Merkmal.

    'Naiv' = Merkmale werden als unabhängig angenommen. Trotzdem oft erstaunlich gut, sehr schnell,
    braucht wenig Daten. var_smoothing verhindert Division durch ~0 bei konstanten Merkmalen.
    """
    name = "naive_bayes"

    def __init__(self, var_smoothing: float = 1e-6) -> None:
        self.var_smoothing = var_smoothing

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GaussianNaiveBayes":
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=int)
        self.classes_ = np.unique(y)
        self.n_classes_ = int(y.max()) + 1
        self.mean_ = np.zeros((self.n_classes_, X.shape[1]))
        self.var_ = np.ones((self.n_classes_, X.shape[1]))
        self.log_prior_ = np.full(self.n_classes_, -np.inf)
        eps = self.var_smoothing * X.var(axis=0).max()
        for c in self.classes_:
            Xc = X[y == c]
            self.mean_[c] = Xc.mean(axis=0)
            self.var_[c] = Xc.var(axis=0) + eps
            self.log_prior_[c] = np.log(len(Xc) / len(X))
        return self

    def _log_posterior(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        out = np.full((len(X), self.n_classes_), -np.inf)
        for c in self.classes_:
            ll = -0.5 * (np.log(2 * np.pi * self.var_[c]) + (X - self.mean_[c]) ** 2 / self.var_[c]).sum(axis=1)
            out[:, c] = self.log_prior_[c] + ll
        return out

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        lp = self._log_posterior(X)
        lp[np.isneginf(lp)] = -1e300
        return _softmax(lp)


# =============================================================================
# Kap. 7: Entscheidungsbaum (CART)
# =============================================================================
@dataclass
class _Node:
    counts: np.ndarray
    feature: int | None = None
    threshold: float | None = None
    left: "_Node | None" = None
    right: "_Node | None" = None
    depth: int = 0

    @property
    def is_leaf(self) -> bool:
        return self.feature is None


def gini(counts: np.ndarray) -> float:
    p = counts / max(counts.sum(), 1)
    return float(1.0 - (p ** 2).sum())


def entropy(counts: np.ndarray) -> float:
    p = counts / max(counts.sum(), 1)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


class DecisionTree(BaseClassifier):
    """Binärer Baum: an jedem Knoten die Frage 'Merkmal_j <= Schwelle?', die die Unreinheit am stärksten senkt.

    max_depth / min_samples_leaf begrenzen das Auswendiglernen (Overfitting). Vorteil: der fertige Baum ist
    lesbar (print_rules) -> man kann ERKLÄREN, warum eine Bewegung als 'linear' erkannt wurde.
    """
    name = "decision_tree"

    def __init__(self, max_depth: int = 5, min_samples_leaf: int = 2, criterion: str = "gini") -> None:
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.criterion = criterion

    def fit(self, X: np.ndarray, y: np.ndarray, feature_names: list[str] | None = None) -> "DecisionTree":
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=int)
        self.n_classes_ = int(y.max()) + 1
        self.feature_names_ = feature_names or [f"x{j}" for j in range(X.shape[1])]
        self._impurity = gini if self.criterion == "gini" else entropy
        self.root_ = self._grow(X, y, depth=0)
        return self

    def _grow(self, X: np.ndarray, y: np.ndarray, depth: int) -> _Node:
        counts = np.bincount(y, minlength=self.n_classes_)
        node = _Node(counts=counts, depth=depth)
        if depth >= self.max_depth or len(y) < 2 * self.min_samples_leaf or counts.max() == len(y):
            return node
        best_gain, best = 0.0, None
        parent_imp = self._impurity(counts)
        for j in range(X.shape[1]):
            order = np.argsort(X[:, j])
            xs, ys = X[order, j], y[order]
            left_counts = np.zeros(self.n_classes_)
            right_counts = counts.astype(float).copy()
            for i in range(len(ys) - 1):
                left_counts[ys[i]] += 1
                right_counts[ys[i]] -= 1
                if xs[i] == xs[i + 1]:
                    continue  # gleiche Werte können nicht getrennt werden
                n_l, n_r = i + 1, len(ys) - i - 1
                if n_l < self.min_samples_leaf or n_r < self.min_samples_leaf:
                    continue
                gain = parent_imp - (n_l * self._impurity(left_counts) + n_r * self._impurity(right_counts)) / len(ys)
                if gain > best_gain + 1e-12:
                    best_gain, best = gain, (j, (xs[i] + xs[i + 1]) / 2)
        if best is None:
            return node
        j, thr = best
        mask = X[:, j] <= thr
        node.feature, node.threshold = j, float(thr)
        node.left = self._grow(X[mask], y[mask], depth + 1)
        node.right = self._grow(X[~mask], y[~mask], depth + 1)
        return node

    def _leaf(self, x: np.ndarray) -> _Node:
        node = self.root_
        while not node.is_leaf:
            node = node.left if x[node.feature] <= node.threshold else node.right  # type: ignore[index]
        return node

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        out = np.zeros((len(X), self.n_classes_))
        for i, x in enumerate(X):
            c = self._leaf(x).counts
            out[i] = c / max(c.sum(), 1)
        return out

    def print_rules(self, class_names: list[str] | None = None) -> str:
        """Baum als lesbarer Text. Achtung: Schwellen beziehen sich auf die (ggf. skalierten) Eingabemerkmale."""
        names = class_names or [str(i) for i in range(self.n_classes_)]

        def render(node: _Node) -> list[str]:
            if node.is_leaf:
                return [f"-> {names[int(node.counts.argmax())]}  (n={int(node.counts.sum())}, Verteilung {node.counts.astype(int).tolist()})"]
            out = [f"{self.feature_names_[node.feature]} <= {node.threshold:.4g} ?"]
            for branch, child, last in (("ja:  ", node.left, False), ("nein:", node.right, True)):
                sub = render(child)  # type: ignore[arg-type]
                out.append(f"{'└─ ' if last else '├─ '}{branch} {sub[0]}")
                out.extend(f"{'   ' if last else '│  '}      {line}" for line in sub[1:])
            return out

        return "\n".join(render(self.root_))


# =============================================================================
# Kap. 9: Perzeptron (One-vs-Rest)
# =============================================================================
class Perceptron(BaseClassifier):
    """Rosenblatt-Perzeptron: w <- w + lr·(ziel - ausgabe)·x. Findet nur LINEAR trennbare Klassen.

    Für k Klassen werden k Perzeptrons trainiert ("Klasse c gegen Rest"), die Vorhersage ist das
    Perzeptron mit dem größten Wert w·x+b. errors_per_epoch_ zeigt die Konvergenz (sollte gegen 0 gehen;
    bleibt sie hoch, sind die Klassen nicht linear trennbar -> MLP oder andere Merkmale).
    """
    name = "perceptron"

    def __init__(self, lr: float = 0.01, epochs: int = 200, shuffle: bool = True, seed: int = 0) -> None:
        self.lr = lr
        self.epochs = epochs
        self.shuffle = shuffle
        self.seed = seed

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Perceptron":
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=int)
        rng = np.random.default_rng(self.seed)
        n, d = X.shape
        self.n_classes_ = int(y.max()) + 1
        self.W_ = np.zeros((d, self.n_classes_))
        self.b_ = np.zeros(self.n_classes_)
        T = 2 * _one_hot(y, self.n_classes_) - 1  # Ziel: +1 für eigene Klasse, -1 sonst
        self.errors_per_epoch_: list[int] = []
        for _ in range(self.epochs):
            order = rng.permutation(n) if self.shuffle else np.arange(n)
            errors = 0
            for i in order:
                out = np.where(X[i] @ self.W_ + self.b_ >= 0, 1.0, -1.0)
                delta = T[i] - out                      # 0 wenn richtig, ±2 wenn falsch
                if np.any(delta != 0):
                    errors += 1
                    self.W_ += self.lr * np.outer(X[i], delta)
                    self.b_ += self.lr * delta
            self.errors_per_epoch_.append(errors)
            if errors == 0:
                break
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=float) @ self.W_ + self.b_

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return _softmax(self.decision_function(X))


# =============================================================================
# Kap. 10/11: Mehrschichtiges Perzeptron mit Backpropagation
# =============================================================================
_ACTIVATIONS: dict[str, tuple[Callable, Callable]] = {
    # name: (f(z), f'(z) ausgedrückt über a=f(z) oder z)
    "tanh": (np.tanh, lambda z, a: 1 - a ** 2),
    "sigmoid": (lambda z: 1 / (1 + np.exp(-z)), lambda z, a: a * (1 - a)),
    "relu": (lambda z: np.maximum(0, z), lambda z, a: (z > 0).astype(float)),
}


class MLP(BaseClassifier):
    """Vollvernetztes Netz: Eingabe -> versteckte Schichten -> Softmax-Ausgabe, Loss = Kreuzentropie.

    Lernen = Gradientenabstieg; die Gradienten liefert Backpropagation (Kettenregel rückwärts durchs Netz).
    loss_history_ zeigt die Konvergenz. l2 = Gewichtsstrafe gegen Overfitting.
    """
    name = "mlp"

    def __init__(self, hidden: tuple[int, ...] = (16,), lr: float = 0.05, epochs: int = 500, batch_size: int = 16,
                 activation: str = "tanh", l2: float = 1e-4, seed: int = 0) -> None:
        self.hidden = tuple(hidden)
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.activation = activation
        self.l2 = l2
        self.seed = seed

    def _init(self, d_in: int, k: int, rng: np.random.Generator) -> None:
        sizes = (d_in, *self.hidden, k)
        self.W_ = [rng.normal(0, np.sqrt(2.0 / (a + b)), size=(a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b_ = [np.zeros(b) for b in sizes[1:]]

    def _forward(self, X: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
        f, _ = _ACTIVATIONS[self.activation]
        zs, acts = [], [X]
        a = X
        for i, (W, b) in enumerate(zip(self.W_, self.b_)):
            z = a @ W + b
            a = _softmax(z) if i == len(self.W_) - 1 else f(z)
            zs.append(z)
            acts.append(a)
        return zs, acts

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MLP":
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=int)
        rng = np.random.default_rng(self.seed)
        n, d = X.shape
        self.n_classes_ = int(y.max()) + 1
        self._init(d, self.n_classes_, rng)
        Y = _one_hot(y, self.n_classes_)
        _, df = _ACTIVATIONS[self.activation]
        self.loss_history_: list[float] = []
        for _ in range(self.epochs):
            order = rng.permutation(n)
            epoch_loss = 0.0
            for start in range(0, n, self.batch_size):
                idx = order[start : start + self.batch_size]
                zs, acts = self._forward(X[idx])
                probs = acts[-1]
                epoch_loss += -np.sum(Y[idx] * np.log(probs + 1e-12))
                # Backpropagation: Fehler der Ausgabeschicht (Softmax + Kreuzentropie) = probs - Y
                delta = (probs - Y[idx]) / len(idx)
                for layer in range(len(self.W_) - 1, -1, -1):
                    gW = acts[layer].T @ delta + self.l2 * self.W_[layer]
                    gb = delta.sum(axis=0)
                    if layer > 0:
                        delta = (delta @ self.W_[layer].T) * df(zs[layer - 1], acts[layer])
                    self.W_[layer] -= self.lr * gW
                    self.b_[layer] -= self.lr * gb
            self.loss_history_.append(epoch_loss / n)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._forward(np.asarray(X, dtype=float))[1][-1]


# =============================================================================
# Bewertung: Kreuzvalidierung & Modellvergleich
# =============================================================================
def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def stratified_folds(y: np.ndarray, k: int, seed: int = 0) -> list[np.ndarray]:
    """Teilt Indizes in k Folds mit ähnlicher Klassenverteilung."""
    rng = np.random.default_rng(seed)
    folds: list[list[int]] = [[] for _ in range(k)]
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        for i, j in enumerate(idx):
            folds[i % k].append(int(j))
    return [np.asarray(f) for f in folds]


def cross_validate(factory: Callable[[], BaseClassifier], X: np.ndarray, y: np.ndarray, k: int = 5,
                   scale: bool = True, seed: int = 0) -> dict:
    """k-fache Kreuzvalidierung. Bei wenigen Daten (Teil 2!) die einzig verlässliche Bewertung.

    Rückgabe: mean_accuracy, std_accuracy, fold_accuracies, confusion (über alle Folds summiert).
    """
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=int)
    folds = stratified_folds(y, k, seed)
    n_classes = int(y.max()) + 1
    accs, cm = [], np.zeros((n_classes, n_classes), dtype=int)
    for i in range(k):
        test_idx = folds[i]
        train_idx = np.concatenate([folds[j] for j in range(k) if j != i])
        Xtr, Xte = X[train_idx], X[test_idx]
        if scale:
            sc = StandardScaler().fit(Xtr)
            Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
        model = factory().fit(Xtr, y[train_idx])
        pred = model.predict(Xte)
        accs.append(accuracy(y[test_idx], pred))
        for t, p in zip(y[test_idx], pred):
            cm[t, p] += 1
    return {"mean_accuracy": float(np.mean(accs)), "std_accuracy": float(np.std(accs)),
            "fold_accuracies": [float(a) for a in accs], "confusion": cm}


def compare_classifiers(X: np.ndarray, y: np.ndarray, k: int = 5, seed: int = 0,
                        candidates: dict[str, Callable[[], BaseClassifier]] | None = None) -> list[dict]:
    """Vergleicht Standardkandidaten per Kreuzvalidierung -> Liste sortiert nach Genauigkeit."""
    candidates = candidates or {
        "kNN (k=3)": lambda: KNN(k=3),
        "kNN (k=5, gewichtet)": lambda: KNN(k=5, weighted=True),
        "Naive Bayes": lambda: GaussianNaiveBayes(),
        "Entscheidungsbaum (Tiefe 4)": lambda: DecisionTree(max_depth=4),
        "Perzeptron": lambda: Perceptron(lr=0.01, epochs=200),
        "MLP (16 Neuronen)": lambda: MLP(hidden=(16,), epochs=300),
    }
    rows = []
    for name, fac in candidates.items():
        res = cross_validate(fac, X, y, k=k, seed=seed)
        rows.append({"model": name, **res})
    return sorted(rows, key=lambda r: -r["mean_accuracy"])


@dataclass
class MotionModelBundle:
    """Alles, was das Live-System für Teil 2 braucht: Skalierer + Klassifikator + Merkmalsnamen + Klassen."""
    classifier: BaseClassifier
    scaler: StandardScaler | None
    feature_names: list[str]
    classes: list[str]
    meta: dict = field(default_factory=dict)

    def predict(self, features: np.ndarray) -> tuple[str, np.ndarray]:
        X = np.atleast_2d(np.asarray(features, dtype=float))
        if self.scaler is not None:
            X = self.scaler.transform(X)
        proba = self.classifier.predict_proba(X)[0]
        return self.classes[int(proba.argmax())], proba

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str | Path) -> "MotionModelBundle":
        with open(path, "rb") as f:
            return pickle.load(f)
