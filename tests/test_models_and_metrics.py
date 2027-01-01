import numpy as np
import pytest

from knee_ccp.classical.models import build
from knee_ccp.classical.ordinal import FrankHallOrdinal, RegressionThreshold
from knee_ccp.evaluation.calibration import apply_temperature, ece, fit_temperature
from knee_ccp.evaluation.metrics import compute_all
from knee_ccp.evaluation.stats import friedman_nemenyi, mcnemar
from knee_ccp.neural.numpy_mlp import gradient_check
from knee_ccp.reporting.inference import to_gray, validate_image


def test_gradient_check():
    r = gradient_check()
    assert r["max_relative_error"] < 1e-5, r


def test_metrics_perfect():
    y = np.repeat(np.arange(5), 10)
    m = compute_all(y, np.eye(5)[y], 5)
    assert m["accuracy"] == 1 and m["qwk"] == 1 and m["mcc"] == 1 and m["roc_auc_ovr"] == 1


def test_qwk_penalises_far_errors_more():
    y = np.repeat(np.arange(5), 20)
    near = np.clip(y + 1, 0, 4)
    far = np.clip(y + 3, 0, 4)
    assert compute_all(y, np.eye(5)[near], 5)["qwk"] > compute_all(y, np.eye(5)[far], 5)["qwk"]


@pytest.mark.parametrize("est", [FrankHallOrdinal(C=1.0), RegressionThreshold(C=1.0)])
def test_ordinal_probabilities(est):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 6))
    y = np.clip(np.rint(X[:, 0] * 1.2 + 2), 0, 4).astype(int)
    p = est.fit(X, y).predict_proba(X)
    assert p.shape == (200, 5) and np.allclose(p.sum(1), 1)
    assert compute_all(y, p, 5)["qwk"] > 0.5


def test_scaling_is_inside_the_pipeline():
    """The scaler fitted in a training fold must not see the held-out fold."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 5))
    X[50:] += 10
    y = np.tile(np.arange(5), 20)
    pipe, _ = build("M1_softmax_l2", {}, seed=0)
    pipe.fit(X[:50], y[:50])
    assert np.allclose(pipe.named_steps["scale"].mean_, X[:50].mean(0))
    assert not np.allclose(pipe.named_steps["scale"].mean_, X.mean(0))


def test_mcnemar_identical_predictions():
    y = np.array([0, 1, 1, 0, 1])
    assert mcnemar(y, y, y)["p_value"] == 1.0


def test_friedman_runs():
    import pandas as pd
    rng = np.random.default_rng(0)
    S = pd.DataFrame(rng.random((5, 4)) + np.array([0, 1, 2, 3]), columns=list("abcd"))
    r = friedman_nemenyi(S)
    assert r["avg_ranks"].index[0] == "d" and r["cd"] > 0


def test_temperature_reduces_overconfidence():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 5, 500)
    logits = np.eye(5)[y] * 2 + rng.normal(0, 1.5, (500, 5))
    p = apply_temperature(np.exp(logits) / np.exp(logits).sum(1, keepdims=True), 0.2)  # make it overconfident
    T = fit_temperature(p, y)
    assert T > 1 and ece(apply_temperature(p, T), y) < ece(p, y)


def test_demo_rejects_bad_input():
    assert validate_image(np.zeros((20, 20), np.uint8))
    colour = np.zeros((128, 128, 3), np.uint8)
    colour[..., 0] = 200
    _, warns = to_gray(colour)
    assert warns
    ok = (np.random.default_rng(0).random((128, 128)) * 255).astype(np.uint8)
    assert validate_image(ok) == []
