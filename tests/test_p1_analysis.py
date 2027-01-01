import numpy as np

from knee_ccp.evaluation.predictions import save_predictions
from knee_ccp.reporting.p1_analysis import run_p1_analysis


def _fake(rng, y, noise):
    logits = np.eye(5)[y] * 3 + rng.normal(0, noise, (len(y), 5))
    e = np.exp(logits)
    return e / e.sum(1, keepdims=True)


def test_p1_analysis_runs(cfg):
    """SYNTHETIC predictions only: checks the P1 stage produces its tables and figure."""
    rng = np.random.default_rng(0)
    y = np.tile(np.arange(5), 40)
    yt = np.tile(np.arange(5), 20)
    folds = np.arange(len(y)) % 5
    for name, kind, noise in [("M1_softmax_l2", "classical", 2.0), ("ORD_frank_hall_softmax", "classical", 1.8),
                              ("M7_torch_mlp", "neural", 2.0), ("M8_custom_cnn", "cnn", 1.5),
                              ("M8_custom_cnn_coral", "cnn", 1.4), ("M9_custom_emb_svm", "m9", 1.6)]:
        save_predictions(cfg, name, {"model": name, "kind": kind}, oof_proba=_fake(rng, y, noise), oof_y=y,
                         oof_fold=folds, test_proba=_fake(rng, yt, noise), test_y=yt)
    run_p1_analysis(cfg)
    out = cfg.path("artifacts") / "p1"
    for f in ("p1_summary.md", "handcrafted_vs_deep.csv", "ordinal_vs_nominal.csv", "kl1_kl2_confusion.png"):
        assert (out / f).exists(), f
    import pandas as pd
    assert len(pd.read_csv(out / "ordinal_vs_nominal.csv")) == 4  # two matched pairs x 2 treatments
