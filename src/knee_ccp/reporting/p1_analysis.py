"""P1 must-explore analyses, computed from the saved predictions of the shared pipeline.

P2 is P1's task with fewer labels, so the same trained models answer P1's three questions (brief, Section 7):
  1. handcrafted vs deep features   -> best model of each feature route, with McNemar on the test set
  2. ordinal vs nominal grades      -> matched pairs (softmax vs Frank-Hall, SVM vs SVR+thresholds, CE vs CORAL)
  3. the KL-1 / KL-2 confusion       -> where KL-1 and KL-2 knees go, adjacent vs far errors
plus the binary clinical view (KL >= 2 = radiographic OA) named in configs/problems/P1.yaml.

Selection inside each group uses CV scores; test numbers are reported, never used to choose.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from knee_ccp.core.config import Config
from knee_ccp.core.utils import write_json
from knee_ccp.evaluation.metrics import compute_all
from knee_ccp.evaluation.predictions import list_models, load_predictions
from knee_ccp.evaluation.stats import mcnemar

ROUTES = {
    "Handcrafted features + classical (M-1..M-6)": lambda n, k: k == "classical" and not n.startswith("ORD_"),
    "Handcrafted features + MLP (M-7)": lambda n, k: n.startswith("M7_"),
    "End-to-end CNN (M-8)": lambda n, k: k == "cnn",
    "CNN embeddings + classical (M-9)": lambda n, k: k == "m9",
}

ORDINAL_PAIRS = [
    ("Linear", "M1_softmax_l2", "ORD_frank_hall_softmax", "softmax vs Frank-Hall cumulative logits"),
    ("Kernel", "M4_svm_rbf", "ORD_regression_threshold_svr", "SVM classifier vs SVR + rounding"),
    ("Custom CNN", "M8_custom_cnn", "M8_custom_cnn_coral", "cross-entropy vs CORAL head"),
    ("ResNet-18", "M8_resnet18", "M8_resnet18_coral", "cross-entropy vs CORAL head"),
]

COLS = ["f1_macro", "qwk", "mcc", "accuracy", "mae_grade", "far_error_rate"]


def _cv(p: dict, K: int) -> dict:
    ok = p["oof_fold"] >= 0
    if not ok.any():
        return {}
    folds = p["oof_fold"][ok]
    fm = [compute_all(p["oof_y"][ok][folds == f], p["oof_proba"][ok][folds == f], K) for f in np.unique(folds)]
    return {m: float(np.nanmean([x[m] for x in fm])) for m in fm[0]}


def _load_all(cfg: Config) -> dict:
    out = {}
    for n in list_models(cfg):
        p = load_predictions(cfg, n)
        p["cv"] = _cv(p, cfg.n_classes)
        p["test"] = compute_all(p["test_y"], p["test_proba"], cfg.n_classes)
        out[n] = p
    return out


def handcrafted_vs_deep(preds: dict, K: int) -> tuple[pd.DataFrame, list[dict]]:
    rows, best = [], {}
    for route, rule in ROUTES.items():
        cands = [n for n, p in preds.items() if rule(n, p["meta"].get("kind"))]
        if not cands:
            continue
        key = lambda n: preds[n]["cv"].get("f1_macro", -1)  # noqa: E731  (choose on CV, not test)
        n = max(cands, key=key)
        best[route] = n
        p = preds[n]
        rows.append({"route": route, "best_model (by CV F1)": n,
                     **{f"cv_{m}": p["cv"].get(m, np.nan) for m in ("f1_macro", "qwk")},
                     **{f"test_{m}": p["test"][m] for m in COLS},
                     "infer_ms": p["meta"].get("infer_ms_per_sample")})
    tests = []
    names = list(best.items())
    for i, (ra, a) in enumerate(names):
        for rb, b in names[i + 1:]:
            y = preds[a]["test_y"]
            r = mcnemar(y, preds[a]["test_proba"].argmax(1), preds[b]["test_proba"].argmax(1))
            # keep the route names separate from McNemar's discordant counts (both were called "b" before)
            tests.append({"route_a": ra, "route_b": rb, "model_a": a, "model_b": b, "a_right_b_wrong": r["b"],
                          "a_wrong_b_right": r["c"], "statistic": r["statistic"], "p_value": r["p_value"],
                          "method": r["method"]})
    return pd.DataFrame(rows), tests


def ordinal_vs_nominal(preds: dict) -> pd.DataFrame:
    rows = []
    for family, nom, ordi, how in ORDINAL_PAIRS:
        if nom in preds and ordi in preds:
            for kind, n in (("nominal", nom), ("ordinal", ordi)):
                p = preds[n]
                rows.append({"family": family, "comparison": how, "treatment": kind, "model": n,
                             "cv_f1_macro": p["cv"].get("f1_macro", np.nan), "cv_qwk": p["cv"].get("qwk", np.nan),
                             **{f"test_{m}": p["test"][m] for m in COLS}})
    return pd.DataFrame(rows)


def kl1_kl2(preds: dict, models: list[str], class_names: list[str], out) -> pd.DataFrame:
    rows = []
    K = len(class_names)
    for n in models:
        p = preds[n]
        y, pred = p["test_y"], p["test_proba"].argmax(1)
        cm = confusion_matrix(y, pred, labels=range(K))
        r1, r2 = cm[1] / max(cm[1].sum(), 1), cm[2] / max(cm[2].sum(), 1)
        err = pred != y
        rows.append({"model": n,
                     "KL1 recall": r1[1], "KL1 -> KL0": r1[0], "KL1 -> KL2": r1[2], "KL1 -> KL3/4": r1[3:].sum(),
                     "KL2 recall": r2[2], "KL2 -> KL1": r2[1], "KL2 -> KL3": r2[3], "KL2 -> KL0": r2[0],
                     "share of all errors that are adjacent": float((np.abs(pred - y)[err] == 1).mean()) if err.any() else np.nan,
                     "share of all errors involving KL1": float(((y == 1) | (pred == 1))[err].mean()) if err.any() else np.nan})
    df = pd.DataFrame(rows)
    if len(df):
        fig, ax = plt.subplots(1, 2, figsize=(11, max(2.6, 0.55 * len(df) + 1.2)), sharey=True)
        segs1 = [("KL1 recall", "#4C72B0"), ("KL1 -> KL0", "#DD8452"), ("KL1 -> KL2", "#C44E52"), ("KL1 -> KL3/4", "#8172B3")]
        segs2 = [("KL2 recall", "#4C72B0"), ("KL2 -> KL1", "#C44E52"), ("KL2 -> KL0", "#DD8452"), ("KL2 -> KL3", "#8172B3")]
        for a, segs, title in ((ax[0], segs1, "Where true KL1 knees go"), (ax[1], segs2, "Where true KL2 knees go")):
            left = np.zeros(len(df))
            for col, colr in segs:
                a.barh(df["model"], df[col], left=left, color=colr, label=col)
                left += df[col].to_numpy()
            a.set(xlim=(0, 1), title=title, xlabel="share of test knees")
            a.legend(frameon=False, fontsize=7, loc="lower right")
        fig.tight_layout()
        fig.savefig(out / "kl1_kl2_confusion.png", dpi=160)
        plt.close(fig)
    return df


def binary_view(preds: dict, models: list[str]) -> pd.DataFrame:
    rows = []
    for n in models:
        t = preds[n]["test"]
        rows.append({"model": n, "OA sensitivity (KL>=2)": t.get("oa_sensitivity"),
                     "OA specificity": t.get("oa_specificity"), "OA AUC": t.get("oa_auc")})
    return pd.DataFrame(rows)


def run_p1_analysis(cfg: Config) -> None:
    out = cfg.path("artifacts") / "p1"
    out.mkdir(parents=True, exist_ok=True)
    preds = _load_all(cfg)
    if not preds:
        raise SystemExit("no predictions yet -- run the classical / mlp / cnn stages first")
    K, names = cfg.n_classes, cfg.class_names
    hvd, tests = handcrafted_vs_deep(preds, K)
    ovn = ordinal_vs_nominal(preds)
    top = hvd["best_model (by CV F1)"].tolist() if len(hvd) else list(preds)[:3]
    kl = kl1_kl2(preds, top, names, out)
    bv = binary_view(preds, top)
    for df, fn in ((hvd, "handcrafted_vs_deep"), (ovn, "ordinal_vs_nominal"), (kl, "kl1_kl2_confusion"),
                   (bv, "binary_oa_view")):
        df.to_csv(out / f"{fn}.csv", index=False)
    write_json(tests, out / "handcrafted_vs_deep_mcnemar.json")
    missing = [f"{a} / {b}" for _, a, b, _ in ORDINAL_PAIRS if not (a in preds and b in preds)]
    md = ["# P1 analyses (auto-generated from saved predictions; test numbers reported, not used to choose)", "",
          "## 1. Handcrafted vs deep features (best model per route, chosen by CV macro-F1)",
          hvd.to_markdown(index=False, floatfmt=".3f") if len(hvd) else "_no models yet_", "",
          "McNemar (test set) between routes:",
          *[f"- {t['route_a']} vs {t['route_b']}: p = {t['p_value']:.4g} ({t['method']})" for t in tests], "",
          "## 2. Ordinal vs nominal treatment of KL grades",
          ovn.to_markdown(index=False, floatfmt=".3f") if len(ovn) else "_no matched pairs yet_",
          *(["", f"Pairs still to run: {', '.join(missing)}"] if missing else []), "",
          "## 3. The KL-1 / KL-2 confusion (test set)", kl.to_markdown(index=False, floatfmt=".3f"), "",
          "Figure: `kl1_kl2_confusion.png`", "",
          "## Binary clinical view: KL >= 2 = radiographic OA", bv.to_markdown(index=False, floatfmt=".3f")]
    (out / "p1_summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print(f"\n[p1] -> {out}")
