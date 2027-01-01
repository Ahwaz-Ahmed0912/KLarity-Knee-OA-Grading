"""Task D orchestration: benchmark table (D.3), CIs, curves, statistics (D.2), external validation and
calibration (D.4). Reads only artifacts/predictions/<P>/*.npz, so every number traces to a saved prediction.

Model selection uses CV (out-of-fold) scores only. Test and external numbers are reported, never used to choose.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve, roc_curve

from knee_ccp.core.config import Config
from knee_ccp.core.utils import write_json
from knee_ccp.evaluation.calibration import apply_temperature, brier, ece, fit_temperature, reliability_diagram
from knee_ccp.evaluation.metrics import bootstrap_ci, compute_all
from knee_ccp.evaluation.predictions import list_models, load_predictions
from knee_ccp.evaluation.stats import cd_diagram, friedman_nemenyi, mcnemar_matrix

TABLE_METRICS = ["accuracy", "balanced_accuracy", "f1_macro", "f1_weighted", "mcc", "qwk", "roc_auc_ovr",
                 "pr_auc_macro", "recall_macro", "specificity_macro", "adjacent_accuracy", "kl1_to_kl2_rate"]


def _cv_fold_scores(p: dict, K: int, metric: str) -> pd.Series:
    folds = p["oof_fold"]
    vals = {}
    for f in np.unique(folds[folds >= 0]):
        m = folds == f
        vals[int(f)] = compute_all(p["oof_y"][m], p["oof_proba"][m], K)[metric]
    return pd.Series(vals, dtype=float)


def collect(cfg: Config) -> tuple[pd.DataFrame, dict]:
    K = cfg.n_classes
    rows, preds = [], {}
    for name in list_models(cfg):
        p = load_predictions(cfg, name)
        preds[name] = p
        meta = p["meta"]
        row = {"model": name, "family": meta.get("family", ""), "kind": meta.get("kind", "")}
        folds = p["oof_fold"]
        if (folds >= 0).any():
            fm = [compute_all(p["oof_y"][folds == f], p["oof_proba"][folds == f], K)
                  for f in np.unique(folds[folds >= 0])]
            for m in TABLE_METRICS:
                v = [x[m] for x in fm]
                row[f"cv_{m}_mean"], row[f"cv_{m}_sd"] = float(np.nanmean(v)), float(np.nanstd(v))
            row["cv_n_folds"] = len(fm)
        tm = compute_all(p["test_y"], p["test_proba"], K)
        for m in TABLE_METRICS:
            row[f"test_{m}"] = tm[m]
        if "ext_proba" in p:
            em = compute_all(p["ext_y"], p["ext_proba"], K)
            for m in ("accuracy", "f1_macro", "mcc", "qwk", "roc_auc_ovr"):
                row[f"ext_{m}"] = em[m]
                row[f"drop_{m}"] = tm[m] - em[m]
        for k in ("train_seconds", "infer_ms_per_sample", "size_mb", "n_params"):
            row[k] = meta.get(k)
        rows.append(row)
    return pd.DataFrame(rows), preds


def best_per_family(df: pd.DataFrame, key: str = "cv_f1_macro_mean") -> pd.DataFrame:
    d = df.dropna(subset=[key]).sort_values(key, ascending=False)
    return d.groupby("family", as_index=False).head(1).sort_values(key, ascending=False)


def _fmt(m, s=None, d=3):
    if m is None or (isinstance(m, float) and np.isnan(m)):
        return "--"
    return f"{m:.{d}f}" if s is None else f"{m:.{d}f} ± {s:.{d}f}"


def benchmark_markdown(df: pd.DataFrame) -> str:
    """The brief's D.3 table: Acc, F1-macro, MCC, AUC, Sens/Spec, train s, infer ms (CV mean ± sd + test)."""
    lines = ["| Model | Family | CV F1-macro | CV QWK | Test Acc | Test F1-macro | Test MCC | Test QWK | Test AUC | "
             "Sens / Spec | Train (s) | Infer (ms) |", "|" + "---|" * 12]
    for _, r in df.sort_values("cv_f1_macro_mean", ascending=False, na_position="last").iterrows():
        lines.append(f"| {r['model']} | {r['family']} | {_fmt(r.get('cv_f1_macro_mean'), r.get('cv_f1_macro_sd'))} | "
                     f"{_fmt(r.get('cv_qwk_mean'), r.get('cv_qwk_sd'))} | {_fmt(r['test_accuracy'])} | "
                     f"{_fmt(r['test_f1_macro'])} | {_fmt(r['test_mcc'])} | {_fmt(r['test_qwk'])} | "
                     f"{_fmt(r['test_roc_auc_ovr'])} | {_fmt(r['test_recall_macro'], d=2)} / "
                     f"{_fmt(r['test_specificity_macro'], d=2)} | {_fmt(r['train_seconds'], d=1)} | "
                     f"{_fmt(r['infer_ms_per_sample'], d=2)} |")
    return "\n".join(lines)


def benchmark_latex(df: pd.DataFrame) -> str:
    rows = []
    for _, r in df.iterrows():
        rows.append(" & ".join([r["model"].replace("_", r"\_"), _fmt(r["test_accuracy"]), _fmt(r["test_f1_macro"]),
                                _fmt(r["test_mcc"]), _fmt(r["test_roc_auc_ovr"]),
                                f"{_fmt(r['test_recall_macro'], d=2)}/{_fmt(r['test_specificity_macro'], d=2)}",
                                _fmt(r["train_seconds"], d=1), _fmt(r["infer_ms_per_sample"], d=2)]) + r" \\")
    return "\n".join([r"\begin{tabular}{lccccccc}", r"\toprule",
                      r"Model & Acc. & F1-macro & MCC & AUC & Sens./Spec. & Train (s) & Infer. (ms) \\",
                      r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"])


def roc_pr_curves(preds: dict, names: list[str], K: int, out) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for n in names:
        p = preds[n]
        Y = np.eye(K)[p["test_y"]]
        fpr, tpr, _ = roc_curve(Y.ravel(), p["test_proba"].ravel())  # micro-average over one-vs-rest
        pr, rc, _ = precision_recall_curve(Y.ravel(), p["test_proba"].ravel())
        ax[0].plot(fpr, tpr, label=n)
        ax[1].plot(rc, pr, label=n)
    ax[0].plot([0, 1], [0, 1], ls="--", color="#888")
    ax[0].set(title="ROC (test, micro-averaged one-vs-rest)", xlabel="FPR", ylabel="TPR")
    ax[1].set(title="Precision-recall (test, micro-averaged)", xlabel="recall", ylabel="precision")
    ax[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "roc_pr_top_models.png", dpi=160)
    plt.close(fig)


def per_class_roc(p: dict, K: int, class_names, path) -> None:
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    for c in range(K):
        y = (p["test_y"] == c).astype(int)
        if y.any() and (1 - y).any():
            fpr, tpr, _ = roc_curve(y, p["test_proba"][:, c])
            ax.plot(fpr, tpr, label=class_names[c])
    ax.plot([0, 1], [0, 1], ls="--", color="#888")
    ax.set(title="One-vs-rest ROC per KL grade", xlabel="FPR", ylabel="TPR")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def confusion(p: dict, class_names, title, path) -> None:
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ConfusionMatrixDisplay.from_predictions(p["test_y"], p["test_proba"].argmax(1), display_labels=class_names,
                                            normalize="true", values_format=".2f", ax=ax, colorbar=False)
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def five_by_two(cfg: Config, fam: pd.DataFrame, n_models: int = 3) -> list[dict]:
    import joblib

    from knee_ccp.evaluation.stats import five_by_two_cv_ttest
    from knee_ccp.features.store import load_feature_pool
    mdir = cfg.path("artifacts") / "models" / cfg.code
    cands = [n for n in fam[fam["kind"] == "classical"]["model"] if (mdir / f"{n}.joblib").exists()][:n_models]
    if len(cands) < 2:
        return []
    F, y, *_ = load_feature_pool(cfg)
    ests = {n: joblib.load(mdir / f"{n}.joblib")["model"] for n in cands}
    res = []
    for i, a in enumerate(cands):
        for b in cands[i + 1:]:
            r = five_by_two_cv_ttest(ests[a], ests[b], F, y, seed=cfg.seed)
            res.append({"model_a": a, "model_b": b, **r})
            print(f"  [5x2cv] {a} vs {b}: t={r['t']:.3f} p={r['p_value']:.3f}")
    return res


def run_evaluation(cfg: Config, top_k: int = 3) -> pd.DataFrame:
    out = cfg.path("artifacts") / "taskD"
    out.mkdir(parents=True, exist_ok=True)
    K, names_c = cfg.n_classes, cfg.class_names
    df, preds = collect(cfg)
    if df.empty:
        raise SystemExit("no predictions yet -- run the classical / neural stages first")
    df.to_csv(out / "benchmark_full.csv", index=False)
    fam = best_per_family(df)
    fam.to_csv(out / "benchmark_best_per_family.csv", index=False)
    (out / "benchmark.md").write_text("# Benchmark (best variant per family; selection by CV macro-F1)\n\n" +
                                      benchmark_markdown(fam) + "\n\n# All variants\n\n" + benchmark_markdown(df),
                                      encoding="utf-8")
    (out / "benchmark_table.tex").write_text(benchmark_latex(fam), encoding="utf-8")
    top = fam["model"].head(top_k).tolist()
    # Bootstrap CIs on the locked test set
    cis = {n: bootstrap_ci(preds[n]["test_y"], preds[n]["test_proba"], K,
                           n=int(cfg.get("project.bootstrap.n_resamples", 1000)), seed=cfg.seed)
           for n in fam["model"]}
    write_json(cis, out / "test_bootstrap_ci.json")
    # Curves and confusion matrices
    roc_pr_curves(preds, top, K, out)
    for n in top:
        confusion(preds[n], names_c, f"{n} (test, row-normalised)", out / f"confusion_{n}.png")
        per_class_roc(preds[n], K, names_c, out / f"roc_per_class_{n}.png")
    # Statistics: Friedman / Nemenyi on outer-fold F1 of the best model per family
    with_cv = fam.dropna(subset=["cv_f1_macro_mean"])
    stats_out = {}
    if len(with_cv) >= 3:
        S = pd.DataFrame({n: _cv_fold_scores(preds[n], K, "f1_macro") for n in with_cv["model"]}).dropna()
        if len(S) >= 2:
            fr = friedman_nemenyi(S)
            stats_out["friedman"] = {"chi2": fr["chi2"], "p_value": fr["p_value"], "cd": fr["cd"], "k": fr["k"],
                                     "n_blocks": fr["n"], "avg_ranks": fr["avg_ranks"].to_dict()}
            cd_diagram(fr["avg_ranks"], fr["cd"], out / "critical_difference_diagram.png")
            if fr["nemenyi_p"] is not None:
                fr["nemenyi_p"].to_csv(out / "nemenyi_pvalues.csv")
    # McNemar on the test set between family-best models
    mc = mcnemar_matrix(preds[fam["model"].iloc[0]]["test_y"],
                        {n: preds[n]["test_proba"].argmax(1) for n in fam["model"]})
    mc.to_csv(out / "mcnemar_pvalues_test.csv")
    # Dietterich 5x2cv paired t-test between the top classical models (refit from their saved pipelines)
    stats_out["five_by_two_cv"] = five_by_two(cfg, fam)
    # Calibration: temperature fitted on OOF predictions, applied to test
    cal_rows, curves = [], {}
    for n in top:
        p = preds[n]
        ok = p["oof_fold"] >= 0
        T = fit_temperature(p["oof_proba"][ok], p["oof_y"][ok]) if ok.any() else 1.0
        pt = apply_temperature(p["test_proba"], T)
        cal_rows.append({"model": n, "temperature": T, "ece_before": ece(p["test_proba"], p["test_y"]),
                         "ece_after": ece(pt, p["test_y"]), "brier_before": brier(p["test_proba"], p["test_y"]),
                         "brier_after": brier(pt, p["test_y"])})
        curves[f"{n}"] = (p["test_proba"], p["test_y"])
        curves[f"{n} +T"] = (pt, p["test_y"])
    pd.DataFrame(cal_rows).to_csv(out / "calibration.csv", index=False)
    reliability_diagram(curves, out / "reliability_diagram.png")
    # External validation (top-k by CV, no retuning)
    ext_cols = [c for c in df.columns if c.startswith(("ext_", "drop_"))]
    if ext_cols:
        df[df["model"].isin(top)][["model", "test_f1_macro", "test_qwk", *ext_cols]].to_csv(
            out / "external_validation_top3.csv", index=False)
    write_json(stats_out, out / "statistics.json")
    print(f"[taskD] benchmark + statistics + calibration -> {out}")
    print(benchmark_markdown(fam))
    return df
