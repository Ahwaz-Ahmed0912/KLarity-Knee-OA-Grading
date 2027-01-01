"""Calibration (Task D.4): ECE, multi-class Brier, reliability diagrams, temperature scaling.

Temperature is fitted on out-of-fold (pool) predictions -- held-out data that is not the test set --
and then applied unchanged to the test and external predictions."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar


def ece(proba, y, n_bins: int = 15) -> float:
    conf = proba.max(1)
    correct = proba.argmax(1) == y
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(e)


def brier(proba, y) -> float:
    Y = np.eye(proba.shape[1])[y]
    return float(np.mean(np.sum((proba - Y) ** 2, axis=1)))


def apply_temperature(proba, T: float) -> np.ndarray:
    logp = np.log(np.clip(proba, 1e-12, 1)) / T
    logp -= logp.max(1, keepdims=True)
    e = np.exp(logp)
    return e / e.sum(1, keepdims=True)


def fit_temperature(proba, y) -> float:
    def nll(T):
        p = apply_temperature(proba, T)
        return -np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, None)))
    return float(minimize_scalar(nll, bounds=(0.05, 20.0), method="bounded").x)


def reliability_diagram(curves: dict[str, tuple[np.ndarray, np.ndarray]], path, n_bins: int = 10):
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    ax.plot([0, 1], [0, 1], ls="--", color="#888", lw=1)
    bins = np.linspace(0, 1, n_bins + 1)
    for name, (proba, y) in curves.items():
        conf, correct = proba.max(1), proba.argmax(1) == y
        xs, ys = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (conf > lo) & (conf <= hi)
            if m.sum() >= 5:
                xs.append(conf[m].mean())
                ys.append(correct[m].mean())
        ax.plot(xs, ys, marker="o", label=f"{name} (ECE {ece(proba, y):.3f})")
    ax.set(xlabel="confidence", ylabel="accuracy", title="Reliability diagram (test)", xlim=(0, 1), ylim=(0, 1))
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
