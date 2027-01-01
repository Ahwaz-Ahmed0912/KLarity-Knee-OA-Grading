"""M-7 (from scratch): a 1-2 hidden-layer MLP in pure NumPy, with a numerical gradient check.

Shapes (N = batch size, D = input features, H1/H2 = hidden units, K = classes):
  X  (N, D)
  W1 (D, H1)   b1 (H1,)   Z1 = X @ W1 + b1          A1 = act(Z1)          (N, H1)
  W2 (H1, H2)  b2 (H2,)   Z2 = A1 @ W2 + b2         A2 = act(Z2)          (N, H2)   [2nd hidden layer, optional]
  Wo (H, K)    bo (K,)    S  = A_last @ Wo + bo     P  = softmax(S)       (N, K)
Loss: mean cross-entropy  L = -1/N * sum_n log P[n, y_n]  +  l2/2 * sum ||W||^2   (biases not penalised)
Backprop: dS = (P - Y_onehot) / N ;  dW = A_prev.T @ dS + l2 * W ;  db = dS.sum(0) ;  dA_prev = dS @ W.T
          dZ = dA * act'(Z)
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


def _act(name):
    if name == "relu":
        return (lambda z: np.maximum(z, 0)), (lambda z: (z > 0).astype(z.dtype))
    if name == "tanh":
        return np.tanh, (lambda z: 1 - np.tanh(z) ** 2)
    if name == "sigmoid":
        s = lambda z: 1 / (1 + np.exp(-z))  # noqa: E731
        return s, (lambda z: s(z) * (1 - s(z)))
    raise ValueError(name)


def softmax(S: np.ndarray) -> np.ndarray:
    S = S - S.max(1, keepdims=True)  # numerical stability
    E = np.exp(S)
    return E / E.sum(1, keepdims=True)


class NumpyMLP(BaseEstimator, ClassifierMixin):
    def __init__(self, hidden=(128, 64), activation="relu", lr=0.05, batch_size=64, epochs=60, l2=1e-4,
                 momentum=0.9, seed=0, val_fraction=0.1, verbose=False):
        self.hidden = hidden
        self.activation = activation
        self.lr = lr
        self.batch_size = batch_size
        self.epochs = epochs
        self.l2 = l2
        self.momentum = momentum
        self.seed = seed
        self.val_fraction = val_fraction
        self.verbose = verbose

    # ----- parameters -------------------------------------------------------------------------------
    def _init(self, D, K):
        rng = np.random.default_rng(self.seed)
        sizes = [D, *self.hidden, K]
        self.params_ = {}
        for i in range(len(sizes) - 1):
            fan_in = sizes[i]
            scale = np.sqrt(2.0 / fan_in) if self.activation == "relu" else np.sqrt(1.0 / fan_in)  # He / Xavier
            self.params_[f"W{i}"] = rng.normal(0, scale, (sizes[i], sizes[i + 1]))
            self.params_[f"b{i}"] = np.zeros(sizes[i + 1])
        self.n_layers_ = len(sizes) - 1

    # ----- forward / backward -----------------------------------------------------------------------
    def _forward(self, X):
        f, _ = _act(self.activation)
        cache = {"A0": X}
        A = X
        for i in range(self.n_layers_):
            Z = A @ self.params_[f"W{i}"] + self.params_[f"b{i}"]
            cache[f"Z{i}"] = Z
            A = softmax(Z) if i == self.n_layers_ - 1 else f(Z)
            cache[f"A{i + 1}"] = A
        return A, cache

    def _loss(self, P, Y):
        N = Y.shape[0]
        data = -np.log(np.clip(P[np.arange(N), Y], 1e-12, None)).mean()
        reg = 0.5 * self.l2 * sum((self.params_[f"W{i}"] ** 2).sum() for i in range(self.n_layers_))
        return data + reg

    def _backward(self, cache, Y):
        _, df = _act(self.activation)
        N = Y.shape[0]
        grads = {}
        dZ = cache[f"A{self.n_layers_}"].copy()
        dZ[np.arange(N), Y] -= 1
        dZ /= N                                                  # dL/dS for softmax + cross-entropy
        for i in reversed(range(self.n_layers_)):
            A_prev = cache[f"A{i}"]
            grads[f"W{i}"] = A_prev.T @ dZ + self.l2 * self.params_[f"W{i}"]
            grads[f"b{i}"] = dZ.sum(0)
            if i > 0:
                dA = dZ @ self.params_[f"W{i}"].T
                dZ = dA * df(cache[f"Z{i - 1}"])
        return grads

    # ----- training ---------------------------------------------------------------------------------
    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        Y = np.searchsorted(self.classes_, y)
        rng = np.random.default_rng(self.seed)
        idx = rng.permutation(len(Y))
        n_val = int(self.val_fraction * len(Y))
        va, tr = idx[:n_val], idx[n_val:]
        self._init(X.shape[1], len(self.classes_))
        vel = {k: np.zeros_like(v) for k, v in self.params_.items()}
        self.history_ = {"train_loss": [], "val_loss": []}
        best, best_params = np.inf, None
        for ep in range(self.epochs):
            order = rng.permutation(tr)
            for s in range(0, len(order), self.batch_size):
                b = order[s:s + self.batch_size]
                P, cache = self._forward(X[b])
                g = self._backward(cache, Y[b])
                for k in self.params_:                             # SGD with momentum
                    vel[k] = self.momentum * vel[k] - self.lr * g[k]
                    self.params_[k] += vel[k]
            tl = self._loss(self._forward(X[tr])[0], Y[tr])
            vl = self._loss(self._forward(X[va])[0], Y[va]) if n_val else tl
            self.history_["train_loss"].append(tl)
            self.history_["val_loss"].append(vl)
            if vl < best:
                best, best_params = vl, {k: v.copy() for k, v in self.params_.items()}
            if self.verbose:
                print(f"epoch {ep:3d} train {tl:.4f} val {vl:.4f}")
        self.params_ = best_params  # keep the best-validation weights (simple early stopping)
        return self

    def predict_proba(self, X):
        return self._forward(np.asarray(X, dtype=np.float64))[0]

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]

    def n_parameters(self) -> int:
        return int(sum(v.size for v in self.params_.values()))


def gradient_check(n=10, d=12, hidden=(7, 5), k=5, activation="tanh", l2=1e-3, eps=1e-6, seed=0) -> dict:
    """Compare analytic gradients with central differences on a small random batch.

    Returns the max relative error per parameter tensor; values below ~1e-6 mean backprop is correct.
    (tanh is used by default because ReLU's kink at 0 can produce spurious differences.)
    """
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    Y = rng.integers(0, k, n)
    m = NumpyMLP(hidden=hidden, activation=activation, l2=l2, seed=seed)
    m._init(d, k)
    P, cache = m._forward(X)
    analytic = m._backward(cache, Y)
    report = {}
    for name, W in m.params_.items():
        num = np.zeros_like(W)
        it = np.nditer(W, flags=["multi_index"], op_flags=["readwrite"])
        while not it.finished:
            i = it.multi_index
            old = W[i]
            W[i] = old + eps
            lp = m._loss(m._forward(X)[0], Y)
            W[i] = old - eps
            lm = m._loss(m._forward(X)[0], Y)
            W[i] = old
            num[i] = (lp - lm) / (2 * eps)
            it.iternext()
        rel = np.abs(num - analytic[name]) / np.maximum(1e-12, np.abs(num) + np.abs(analytic[name]))
        report[name] = float(rel.max())
    report["max_relative_error"] = max(report.values())
    return report
