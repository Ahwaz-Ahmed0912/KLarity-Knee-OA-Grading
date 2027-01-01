"""Task C.1 runner: NumPy MLP (+ gradient check) and PyTorch MLP (+ regularisation study) on the handcrafted
features, evaluated on the same outer folds / test / external sets as the classical models."""
from __future__ import annotations

import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from knee_ccp.core.config import Config
from knee_ccp.core.utils import log_run, set_seed, write_json
from knee_ccp.data.splits import load_splits
from knee_ccp.evaluation.metrics import compute_all, mean_sd
from knee_ccp.evaluation.predictions import save_predictions
from knee_ccp.features.store import load_feature_pool, load_features
from knee_ccp.neural.numpy_mlp import NumpyMLP, gradient_check
from knee_ccp.neural.torch_mlp import TorchMLP


def cv_fit_predict(cfg: Config, name: str, family: str, estimator, F, y, folds, test, ext=None,
                   extra_meta: dict | None = None, kind: str = "neural") -> dict:
    """Outer-fold OOF predictions + final refit on the pool + test/external predictions, saved and logged."""
    K = cfg.n_classes
    oof = np.zeros((len(y), K))
    fms = []
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        m = clone(estimator).fit(F[tr], y[tr])
        oof[te] = m.predict_proba(F[te])
        fms.append(compute_all(y[te], oof[te], K))
    t0 = time.perf_counter()
    final = clone(estimator).fit(F, y)
    train_s = time.perf_counter() - t0
    Ft, yt, kt = test
    t0 = time.perf_counter()
    tp = final.predict_proba(Ft)
    infer = 1000 * (time.perf_counter() - t0) / max(len(yt), 1)
    out = {"oof_proba": oof, "oof_y": y, "oof_fold": folds, "test_proba": tp, "test_y": yt, "test_keys": kt}
    if ext is not None:
        Fe, ye, ke = ext
        out.update(ext_proba=final.predict_proba(Fe), ext_y=ye, ext_keys=ke)
    meta = {"model": name, "family": family, "kind": kind, "train_seconds": train_s, "infer_ms_per_sample": infer,
            **(extra_meta or {})}
    save_predictions(cfg, name, meta, **out)
    s = mean_sd(fms)
    log_run(cfg.path("runs_csv"), problem=cfg.code, stage="neural", model=name, variant=name, fold="outer-cv",
            split_checksum=load_splits(cfg)["checksum"], seed=cfg.seed, params=estimator.get_params(deep=False),
            metrics={k: v[0] for k, v in s.items()}, train_seconds=train_s, infer_ms_per_sample=infer,
            n_params=meta.get("n_params"))
    print(f"[{name}] CV f1_macro {s['f1_macro'][0]:.3f} +/- {s['f1_macro'][1]:.3f} | QWK {s['qwk'][0]:.3f}")
    return {"final": final, "summary": s}


def _plot_history(hist: dict, title: str, path) -> None:
    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.plot(hist["train_loss"], label="train loss")
    ax.plot(hist["val_loss"], label="validation loss")
    ax.set(title=title, xlabel="epoch", ylabel="cross-entropy")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run_mlps(cfg: Config, study: bool = True) -> None:
    set_seed(cfg.seed)
    out = cfg.path("artifacts") / "taskC"
    out.mkdir(parents=True, exist_ok=True)
    gc = gradient_check()
    write_json(gc, out / "numpy_mlp_gradient_check.json")
    print(f"[numpy MLP] gradient check max relative error = {gc['max_relative_error']:.2e}")
    F, y, keys, folds, names = load_feature_pool(cfg)
    Ft, yt, kt, _ = load_features(cfg, "test")
    ext = None
    if load_splits(cfg)["external"]:
        Fe, ye, ke, _ = load_features(cfg, "external")
        ext = (Fe, ye, ke)
    npc = cfg.neural["numpy_mlp"]
    np_mlp = Pipeline([("scale", StandardScaler()),
                       ("clf", NumpyMLP(hidden=tuple(npc["hidden"]), activation=npc["activation"], lr=npc["lr"],
                                        batch_size=npc["batch_size"], epochs=npc["epochs"], l2=npc["l2"],
                                        seed=cfg.seed))])
    r = cv_fit_predict(cfg, "M7_numpy_mlp", "M-7 ANN (NumPy)", np_mlp, F, y, folds, (Ft, yt, kt), ext)
    clf = r["final"].named_steps["clf"]
    _plot_history(clf.history_, "NumPy MLP (final fit)", out / "numpy_mlp_loss.png")
    d = cfg.neural["torch_mlp"]["default"]
    tm = TorchMLP(hidden=tuple(d["hidden"]), activation=d["activation"], dropout=d["dropout"],
                  weight_decay=d["weight_decay"], batch_norm=d["batch_norm"], lr=d["lr"],
                  batch_size=d["batch_size"], max_epochs=d["max_epochs"], patience=d["patience"],
                  device=cfg.get("project.compute.device", "auto"), seed=cfg.seed)
    r = cv_fit_predict(cfg, "M7_torch_mlp", "M-7 ANN (PyTorch)", tm, F, y, folds, (Ft, yt, kt), ext)
    _plot_history(r["final"].history_, "PyTorch MLP (final fit)", out / "torch_mlp_loss.png")
    if study:
        mlp_study(cfg, F, y, folds, d, out)


def mlp_study(cfg: Config, F, y, folds, d: dict, out) -> pd.DataFrame:
    """One-factor-at-a-time study around the default: depth/width, activation, dropout, L2, batch norm,
    early stopping (patience=max_epochs disables it). Scored on outer folds 0-1 to keep it affordable."""
    base = dict(hidden=tuple(d["hidden"]), activation=d["activation"], dropout=d["dropout"],
                weight_decay=d["weight_decay"], batch_norm=d["batch_norm"], lr=d["lr"], batch_size=d["batch_size"],
                max_epochs=min(d["max_epochs"], 100), patience=d["patience"],
                device=cfg.get("project.compute.device", "auto"), seed=cfg.seed)
    s = cfg.neural["torch_mlp"]["study"]
    trials = [("default", {})]
    trials += [(f"hidden={h}", {"hidden": tuple(h)}) for h in s["hidden"]]
    trials += [(f"activation={a}", {"activation": a}) for a in s["activation"]]
    trials += [(f"dropout={p}", {"dropout": p}) for p in s["dropout"]]
    trials += [(f"weight_decay={w}", {"weight_decay": w}) for w in s["weight_decay"]]
    trials += [(f"batch_norm={b}", {"batch_norm": b}) for b in s["batch_norm"]]
    trials += [("no early stopping", {"patience": 10_000})]
    rows = []
    for label, change in trials:
        scores, epochs = [], []
        for f in [0, 1]:
            tr, te = folds != f, folds == f
            m = TorchMLP(**{**base, **change}).fit(F[tr], y[tr])
            scores.append(compute_all(y[te], m.predict_proba(F[te]), cfg.n_classes)["f1_macro"])
            epochs.append(len(m.history_["val_f1"]))
        rows.append({"setting": label, "f1_macro": float(np.mean(scores)), "epochs_run": float(np.mean(epochs))})
        print(f"  [mlp study] {label}: {np.mean(scores):.3f}")
    df = pd.DataFrame(rows)
    df.to_csv(out / "torch_mlp_study.csv", index=False)
    return df
