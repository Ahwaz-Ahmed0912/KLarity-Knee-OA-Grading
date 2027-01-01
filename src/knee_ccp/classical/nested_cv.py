"""Nested cross-validation runner for the classical suite (Task B.1).

Outer loop: the frozen outer folds from splits/<P>.json (unbiased estimate, out-of-fold predictions).
Inner loop: GridSearchCV (3-fold stratified) on the outer-train part only.
Final model: most frequent best params across outer folds, refit on the whole train+val pool,
then scored ONCE on the locked K3 test set and the K4 external set.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import time
from collections import Counter

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold

from knee_ccp.classical.models import build, enable_proba, family
from knee_ccp.core.config import Config
from knee_ccp.core.utils import log_run, set_seed
from knee_ccp.data.splits import load_splits
from knee_ccp.evaluation.metrics import compute_all, mean_sd
from knee_ccp.evaluation.predictions import save_predictions
from knee_ccp.features.store import load_feature_pool, load_features


def _search(pipe, grid, cfg: Config, fast: bool, seed: int):
    inner = StratifiedKFold(int(cfg.get("project.cv.inner_folds", 3)), shuffle=True, random_state=seed)
    n_jobs = int(cfg.get("project.compute.n_jobs", -1))
    scoring = cfg.get("project.cv.scoring", "f1_macro")
    n_combos = int(np.prod([len(v) for v in grid.values()])) if grid else 1
    if fast and n_combos > 6:
        return RandomizedSearchCV(pipe, grid, n_iter=6, cv=inner, scoring=scoring, n_jobs=n_jobs,
                                  random_state=seed, error_score="raise")
    return GridSearchCV(pipe, grid, cv=inner, scoring=scoring, n_jobs=n_jobs, error_score="raise")


def _proba(model, X, n_classes):
    p = model.predict_proba(X)
    if p.shape[1] != n_classes:  # a class missing from a training fold
        full = np.zeros((len(X), n_classes))
        full[:, model.classes_] = p
        p = full
    return p


def _model_size_mb(model) -> float:
    buf = io.BytesIO()
    joblib.dump(model, buf)
    return buf.tell() / 1e6


# ---- resume support (power cuts): every finished outer fold and every finished model is checkpointed ----
def _resume_dir(cfg: Config, name: str, variant: str, grid: dict, selected: bool, fast: bool):
    """One folder per (model, search mode, grid, seed, split). A --fast checkpoint is never reused by a full run,
    and editing a grid or the split starts that model afresh automatically."""
    sig = json.dumps({"variant": variant, "grid": grid, "selected": selected, "fast": fast, "seed": cfg.seed,
                      "split": load_splits(cfg)["checksum"],
                      "inner": int(cfg.get("project.cv.inner_folds", 3)),
                      "scoring": cfg.get("project.cv.scoring", "f1_macro")}, sort_keys=True, default=str)
    h = hashlib.sha256(sig.encode()).hexdigest()[:10]
    return cfg.path("artifacts") / "resume" / cfg.code / f"{name}__{'fast' if fast else 'full'}__{h}"


def _atomic_write(path, write_fn):
    """Write to a temporary file, then rename, so a power cut never leaves a half-written checkpoint."""
    tmp = path.with_name(path.name + ".tmp")
    write_fn(tmp)
    os.replace(tmp, path)


def _save_fold(rdir, f, proba_te, fm, bp, fit_s):
    def w(tmp):
        with open(tmp, "wb") as fh:
            np.savez(fh, proba=proba_te, meta=np.array(json.dumps(
                {"metrics": fm, "best_params": bp, "fit_seconds": fit_s}, default=float)))
    _atomic_write(rdir / f"fold_{int(f)}.npz", w)


def _load_fold(rdir, f):
    p = rdir / f"fold_{int(f)}.npz"
    if not p.exists():
        return None
    try:
        with np.load(p, allow_pickle=False) as d:
            return d["proba"], json.loads(str(d["meta"]))
    except Exception:  # unreadable (e.g. cut mid-write before the rename existed): redo that fold
        return None


def run_variant(cfg: Config, variant: str, selected: bool = False, fast: bool = False, resume: bool = True) -> dict:
    seed = cfg.seed
    set_seed(seed)
    K = cfg.n_classes
    grid = cfg.classical.get(variant, {})
    name = f"{variant}{'__sel' if selected else ''}"
    rdir = _resume_dir(cfg, name, variant, grid, selected, fast)
    done_file = rdir / "DONE.json"
    if resume and done_file.exists():  # checked before loading features, so skipping is instant
        prev = json.loads(done_file.read_text(encoding="utf-8"))
        print(f"[{name}] already finished ({'fast' if fast else 'full'} search) -- skipping. "
              f"CV f1_macro {prev['f1_macro']:.3f} | QWK {prev['qwk']:.3f}   (use --fresh to redo)")
        return {k: tuple(v) for k, v in prev["summary"].items()}
    F, y, keys, folds, names = load_feature_pool(cfg)
    rdir.mkdir(parents=True, exist_ok=True)
    oof = np.zeros((len(y), K))
    fold_metrics, best_params, fit_times = [], [], []
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        ck = _load_fold(rdir, f) if resume else None
        if ck is not None:
            oof[te] = ck[0]
            fm, bp = ck[1]["metrics"], ck[1]["best_params"]
            fold_metrics.append(fm)
            best_params.append(bp)
            fit_times.append(ck[1]["fit_seconds"])
            print(f"  [{name}] fold {f}: f1_macro={fm['f1_macro']:.3f} qwk={fm['qwk']:.3f} {json.loads(bp)}"
                  f"   (resumed from checkpoint)")
            continue
        pipe, g = build(variant, grid, seed, selected=selected)
        search = _search(pipe, g, cfg, fast, seed)
        t0 = time.perf_counter()
        search.fit(F[tr], y[tr])
        best = enable_proba(clone(search.best_estimator_)).fit(F[tr], y[tr])
        fit_times.append(time.perf_counter() - t0)
        oof[te] = _proba(best, F[te], K)
        fm = compute_all(y[te], oof[te], K)
        fold_metrics.append(fm)
        best_params.append(json.dumps(search.best_params_, sort_keys=True, default=str))
        _save_fold(rdir, f, oof[te], fm, best_params[-1], fit_times[-1])
        print(f"  [{name}] fold {f}: f1_macro={fm['f1_macro']:.3f} qwk={fm['qwk']:.3f} {search.best_params_}")
    print(f"  [{name}] refitting the final model on the whole pool...")
    # Final model: modal best params, refit on the whole pool
    params = json.loads(Counter(best_params).most_common(1)[0][0])
    pipe, g = build(variant, grid, seed, selected=selected)
    final = enable_proba(pipe.set_params(**params))
    t0 = time.perf_counter()
    final.fit(F, y)
    train_s = time.perf_counter() - t0
    out = {"oof_proba": oof, "oof_y": y, "oof_keys": keys, "oof_fold": folds}
    Ft, yt, kt, _ = load_features(cfg, "test")
    t0 = time.perf_counter()
    out["test_proba"] = _proba(final, Ft, K)
    infer_ms = 1000 * (time.perf_counter() - t0) / max(len(yt), 1)
    out.update(test_y=yt, test_keys=kt)
    if load_splits(cfg)["external"]:
        Fe, ye, ke, _ = load_features(cfg, "external")
        out.update(ext_proba=_proba(final, Fe, K), ext_y=ye, ext_keys=ke)
    size = _model_size_mb(final)
    meta = {"model": name, "family": family(variant), "kind": "classical", "params": params,
            "train_seconds": train_s, "infer_ms_per_sample": infer_ms, "size_mb": size,
            "n_params": None, "feature_set": "selected" if selected else "all", "best_params_per_fold": best_params,
            "fit_seconds_per_fold": fit_times}
    save_predictions(cfg, name, meta, **out)
    mdir = cfg.path("artifacts") / "models" / cfg.code
    mdir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": final, "feature_names": names}, mdir / f"{name}.joblib")
    summary = mean_sd(fold_metrics)
    log_run(cfg.path("runs_csv"), problem=cfg.code, stage="classical", model=name, variant=variant,
            fold="outer-cv", split_checksum=load_splits(cfg)["checksum"], seed=seed, params=params,
            metrics={k: v[0] for k, v in summary.items()}, train_seconds=train_s,
            infer_ms_per_sample=infer_ms, size_mb=size)
    print(f"[{name}] CV f1_macro {summary['f1_macro'][0]:.3f} +/- {summary['f1_macro'][1]:.3f} | "
          f"QWK {summary['qwk'][0]:.3f} | MCC {summary['mcc'][0]:.3f}")
    _atomic_write(done_file, lambda tmp: tmp.write_text(json.dumps(
        {"f1_macro": summary["f1_macro"][0], "qwk": summary["qwk"][0],
         "summary": {k: list(v) for k, v in summary.items()}}, default=float), encoding="utf-8"))
    return summary


def default_variants(cfg: Config) -> list[str]:
    return list(cfg.classical.keys())
