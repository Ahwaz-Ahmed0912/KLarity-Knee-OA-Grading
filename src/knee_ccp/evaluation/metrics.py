"""The full CCP metric set (Task D.1) + bootstrap confidence intervals."""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             cohen_kappa_score, confusion_matrix, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score)


def specificity_per_class(y, pred, n_classes) -> np.ndarray:
    cm = confusion_matrix(y, pred, labels=range(n_classes))
    tp = np.diag(cm)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    tn = cm.sum() - tp - fp - fn
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(tn + fp > 0, tn / (tn + fp), np.nan)


def compute_all(y, proba, n_classes: int, pred=None) -> dict:
    y = np.asarray(y)
    proba = np.asarray(proba, dtype=float)
    pred = proba.argmax(1) if pred is None else np.asarray(pred)
    labels = list(range(n_classes))
    out = {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "precision_macro": precision_score(y, pred, labels=labels, average="macro", zero_division=0),
        "recall_macro": recall_score(y, pred, labels=labels, average="macro", zero_division=0),
        "specificity_macro": float(np.nanmean(specificity_per_class(y, pred, n_classes))),
        "f1_macro": f1_score(y, pred, labels=labels, average="macro", zero_division=0),
        "f1_weighted": f1_score(y, pred, labels=labels, average="weighted", zero_division=0),
        "mcc": matthews_corrcoef(y, pred),
        "qwk": cohen_kappa_score(y, pred, weights="quadratic", labels=labels),
        "adjacent_accuracy": float(np.mean(np.abs(pred - y) <= 1)),
        "mae_grade": float(np.mean(np.abs(pred - y))),             # ordinal error in KL grades
        "far_error_rate": float(np.mean(np.abs(pred - y) >= 2)),   # errors of 2+ grades
    }
    present = np.unique(y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if len(present) == n_classes:
            out["roc_auc_ovr"] = roc_auc_score(y, proba, multi_class="ovr", labels=labels)
        else:
            out["roc_auc_ovr"] = float("nan")
        Y = np.eye(n_classes)[y]
        aps = [average_precision_score(Y[:, c], proba[:, c]) for c in labels if Y[:, c].any()]
        out["pr_auc_macro"] = float(np.mean(aps)) if aps else float("nan")
    rec = recall_score(y, pred, labels=labels, average=None, zero_division=0)
    spe = specificity_per_class(y, pred, n_classes)
    for c in labels:
        out[f"sens_c{c}"] = float(rec[c])
        out[f"spec_c{c}"] = float(spe[c])
    if n_classes == 5:  # binary clinical view (P1 config): KL >= 2 = radiographic OA
        y_oa, p_oa = (y >= 2).astype(int), proba[:, 2:].sum(1)
        pred_oa = (pred >= 2).astype(int)
        out["oa_sensitivity"] = float(pred_oa[y_oa == 1].mean()) if y_oa.any() else float("nan")
        out["oa_specificity"] = float(1 - pred_oa[y_oa == 0].mean()) if (1 - y_oa).any() else float("nan")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out["oa_auc"] = roc_auc_score(y_oa, p_oa) if 0 < y_oa.sum() < len(y_oa) else float("nan")
    if n_classes >= 3:  # KL-1 / KL-2 confusion (P1 must-explore)
        cm = confusion_matrix(y, pred, labels=labels)
        out["kl1_to_kl2_rate"] = float(cm[1, 2] / cm[1].sum()) if cm[1].sum() else float("nan")
        out["kl2_to_kl1_rate"] = float(cm[2, 1] / cm[2].sum()) if cm[2].sum() else float("nan")
    return {k: float(v) for k, v in out.items()}


def bootstrap_ci(y, proba, n_classes: int, metrics=("accuracy", "f1_macro", "mcc", "qwk", "roc_auc_ovr"),
                 n: int = 1000, alpha: float = 0.05, seed: int = 0) -> dict:
    """Percentile bootstrap CIs over test samples (resampled with replacement)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    proba = np.asarray(proba)
    vals = {m: [] for m in metrics}
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        r = compute_all(y[idx], proba[idx], n_classes)
        for m in metrics:
            vals[m].append(r[m])
    point = compute_all(y, proba, n_classes)
    return {m: {"point": point[m],
                "low": float(np.nanpercentile(vals[m], 100 * alpha / 2)),
                "high": float(np.nanpercentile(vals[m], 100 * (1 - alpha / 2)))} for m in metrics}


def mean_sd(fold_metrics: list[dict]) -> dict:
    keys = fold_metrics[0].keys()
    return {k: (float(np.nanmean([f[k] for f in fold_metrics])), float(np.nanstd([f[k] for f in fold_metrics])))
            for k in keys}
