"""Task D.4 explainability: SHAP for the best tree ensemble, grouped permutation importance for the best
classical model, decision-tree rules (from Task B), and Grad-CAM grids for the CNN checkpoints."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

from knee_ccp.core.config import Config
from knee_ccp.data.images import load_cache
from knee_ccp.evaluation.benchmark import best_per_family, collect
from knee_ccp.explain.gradcam import GradCAM, overlay
from knee_ccp.features.image_features import feature_groups
from knee_ccp.features.store import load_features
from knee_ccp.neural.cnn import build_model


def _transform_until_clf(pipe, X):
    for name, step in pipe.steps[:-1]:
        if name != "smote" and step != "passthrough":
            X = step.transform(X)
    return X


def _selected_names(pipe, names):
    names = np.array(names)
    if "select" in pipe.named_steps:
        names = names[pipe.named_steps["select"].get_support()]
    return list(names)


def shap_tree_ensemble(cfg: Config, df: pd.DataFrame, out) -> None:
    import shap
    mdir = cfg.path("artifacts") / "models" / cfg.code
    ens = df[df["model"].str.startswith("M6_")].sort_values("cv_f1_macro_mean", ascending=False)
    if ens.empty or not (mdir / f"{ens['model'].iloc[0]}.joblib").exists():
        print("[explain] no saved ensemble -- run the classical stage first")
        return
    name = ens["model"].iloc[0]
    bundle = joblib.load(mdir / f"{name}.joblib")
    pipe, names = bundle["model"], bundle["feature_names"]
    Ft, yt, _, _ = load_features(cfg, "test")
    idx = np.random.default_rng(cfg.seed).choice(len(Ft), min(300, len(Ft)), replace=False)
    Xs = _transform_until_clf(pipe, Ft[idx])
    fnames = _selected_names(pipe, names)
    sv = shap.TreeExplainer(pipe.named_steps["clf"]).shap_values(Xs)
    sv = np.stack(sv, -1) if isinstance(sv, list) else sv  # (n, features, classes)
    mean_abs = np.abs(sv).mean(axis=(0, 2))
    imp = pd.Series(mean_abs, index=fnames).sort_values(ascending=False)
    imp.head(30).to_csv(out / f"shap_top30_{name}.csv", header=["mean_abs_shap"])
    groups = {g: float(mean_abs[[i for i, n in enumerate(fnames) if n.split('_')[0] == g]].sum())
              for g in {n.split("_")[0] for n in fnames}}
    pd.Series(groups).sort_values(ascending=False).to_csv(out / f"shap_by_group_{name}.csv", header=["mean_abs_shap"])
    fig, ax = plt.subplots(figsize=(6, 5))
    top = imp.head(20)[::-1]
    ax.barh(top.index, top.values, color="#4C72B0")
    ax.set(title=f"SHAP mean |value| (test sample): {name}", xlabel="mean |SHAP| over classes")
    fig.tight_layout()
    fig.savefig(out / f"shap_top20_{name}.png", dpi=160)
    plt.close(fig)


def grouped_permutation_importance(cfg: Config, model_name: str, out, n_repeats: int = 5) -> pd.DataFrame:
    """Shuffle a whole feature group at once (HOG, LBP, GLCM, ...) and measure the macro-F1 drop on test."""
    mdir = cfg.path("artifacts") / "models" / cfg.code
    bundle = joblib.load(mdir / f"{model_name}.joblib")
    pipe, names = bundle["model"], bundle["feature_names"]
    Ft, yt, _, _ = load_features(cfg, "test")
    base = f1_score(yt, pipe.predict(Ft), average="macro")
    rng = np.random.default_rng(cfg.seed)
    rows = []
    for g, idx in feature_groups(names).items():
        drops = []
        for _ in range(n_repeats):
            Fp = Ft.copy()
            Fp[:, idx] = Fp[rng.permutation(len(Fp))][:, idx]
            drops.append(base - f1_score(yt, pipe.predict(Fp), average="macro"))
        rows.append({"group": g, "f1_drop_mean": float(np.mean(drops)), "f1_drop_sd": float(np.std(drops))})
    df = pd.DataFrame(rows).sort_values("f1_drop_mean", ascending=False)
    df.to_csv(out / f"grouped_permutation_importance_{model_name}.csv", index=False)
    return df


def gradcam_grid(cfg: Config, ckpt_path, out, per_class: int = 2) -> None:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ncfg = ck["neural_cfg"]
    if ck["arch"] == "custom":
        ncfg["cnn_custom"]["head"] = ck["head"]
    else:
        ncfg["cnn_pretrained"]["head"] = ck["head"]
    model = build_model(ck["arch"], ck["n_classes"], ncfg)
    model.load_state_dict(ck["state_dict"])
    cam = GradCAM(model)
    Xt, yt, _ = load_cache(cfg, "test")
    rng = np.random.default_rng(cfg.seed)
    K = ck["n_classes"]
    fig, axes = plt.subplots(K, per_class * 2, figsize=(2.4 * per_class * 2, 2.5 * K))
    axes = np.atleast_2d(axes)
    for c in range(K):
        idx = np.where(yt == c)[0]
        pick = rng.choice(idx, min(len(idx), per_class * 2), replace=False) if len(idx) else []
        for j in range(per_class * 2):
            ax = axes[c, j]
            ax.axis("off")
            if j < len(pick):
                i = pick[j]
                heat, proba = cam(Xt[i])
                ax.imshow(overlay(Xt[i], heat))
                ok = "ok" if proba.argmax() == c else "wrong"
                ax.set_title(f"true KL{c} pred KL{proba.argmax()} ({ok})", fontsize=7)
    fig.suptitle(f"Grad-CAM: {ckpt_path.stem} (test images)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / f"gradcam_{ckpt_path.stem}.png", dpi=150)
    plt.close(fig)


def run_explain(cfg: Config) -> None:
    out = cfg.path("artifacts") / "explain"
    out.mkdir(parents=True, exist_ok=True)
    df, _ = collect(cfg)
    fam = best_per_family(df)
    classical = fam[fam["kind"] == "classical"]["model"].tolist()
    mdir = cfg.path("artifacts") / "models" / cfg.code
    try:
        shap_tree_ensemble(cfg, df, out)
    except ImportError:
        print("[explain] pip install shap for SHAP plots")
    if classical and (mdir / f"{classical[0]}.joblib").exists():
        print(grouped_permutation_importance(cfg, classical[0], out).to_string(index=False))
    for ck in sorted((cfg.path("artifacts") / "checkpoints").glob(f"{cfg.code}_M8_*.pt")):
        gradcam_grid(cfg, ck, out)
    print(f"[explain] -> {out}")
