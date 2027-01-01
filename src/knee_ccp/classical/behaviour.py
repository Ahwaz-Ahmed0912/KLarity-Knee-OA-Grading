"""Task B.2: learning/validation curves, 2-D decision boundaries, tree rules, curse of dimensionality,
softmax coefficients and ensemble importances. Uses the train+val pool and its frozen outer folds only."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import PredefinedSplit, learning_curve, validation_curve
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

from knee_ccp.core.config import Config
from knee_ccp.features.image_features import feature_groups
from knee_ccp.features.store import load_feature_pool


def _subsample(F, y, folds, max_n, seed):
    if len(y) <= max_n:
        return F, y, folds
    idx = np.random.default_rng(seed).choice(len(y), max_n, replace=False)
    return F[idx], y[idx], folds[idx]


def _models(seed):
    return {
        "Softmax (L2)": LogisticRegression(max_iter=3000, class_weight="balanced"),
        "KNN (k=9)": KNeighborsClassifier(9, weights="distance"),
        "Decision tree": DecisionTreeClassifier(max_depth=8, class_weight="balanced", random_state=seed),
        "SVM-RBF": SVC(C=10, gamma="scale", class_weight="balanced"),
    }


def learning_curves(F, y, cv, out, seed):
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.6), sharey=True)
    for ax, (name, m) in zip(axes, _models(seed).items()):
        sizes, tr, va = learning_curve(Pipeline([("s", StandardScaler()), ("m", m)]), F, y, cv=cv,
                                       train_sizes=np.linspace(0.1, 1.0, 6), scoring="f1_macro", n_jobs=-1)
        for s, lab in ((tr, "train"), (va, "validation")):
            ax.plot(sizes, s.mean(1), marker="o", label=lab)
            ax.fill_between(sizes, s.mean(1) - s.std(1), s.mean(1) + s.std(1), alpha=0.15)
        ax.set(title=name, xlabel="training samples")
    axes[0].set_ylabel("macro-F1")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "learning_curves.png", dpi=160)
    plt.close(fig)


def validation_curves(F, y, cv, out, seed):
    specs = [
        ("KNN: k", KNeighborsClassifier(weights="distance"), "m__n_neighbors", [1, 3, 5, 9, 15, 25, 41], False),
        ("Tree: max depth", DecisionTreeClassifier(class_weight="balanced", random_state=seed), "m__max_depth",
         [2, 4, 6, 8, 12, 16, 24], False),
        ("SVM-RBF: C", SVC(gamma="scale", class_weight="balanced"), "m__C", [0.01, 0.1, 1, 10, 100], True),
        ("SVM-RBF: gamma", SVC(C=10, class_weight="balanced"), "m__gamma", [1e-5, 1e-4, 1e-3, 1e-2, 1e-1], True),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.6), sharey=True)
    for ax, (title, m, param, rng, logx) in zip(axes, specs):
        tr, va = validation_curve(Pipeline([("s", StandardScaler()), ("m", m)]), F, y, param_name=param,
                                  param_range=rng, cv=cv, scoring="f1_macro", n_jobs=-1)
        ax.plot(rng, tr.mean(1), marker="o", label="train")
        ax.plot(rng, va.mean(1), marker="o", label="validation")
        if logx:
            ax.set_xscale("log")
        ax.set(title=title)
    axes[0].set_ylabel("macro-F1")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "validation_curves.png", dpi=160)
    plt.close(fig)


def decision_boundaries(F, y, out, class_names, seed):
    Z = PCA(2, random_state=seed).fit_transform(StandardScaler().fit_transform(F))
    xx, yy = np.meshgrid(np.linspace(*np.percentile(Z[:, 0], [1, 99]), 250),
                         np.linspace(*np.percentile(Z[:, 1], [1, 99]), 250))
    grid = np.c_[xx.ravel(), yy.ravel()]
    cmap = plt.get_cmap("viridis", len(class_names))
    fig, axes = plt.subplots(1, 4, figsize=(17, 4))
    for ax, (name, m) in zip(axes, _models(seed).items()):
        m.fit(Z, y)
        ax.contourf(xx, yy, m.predict(grid).reshape(xx.shape), levels=np.arange(len(class_names) + 1) - 0.5,
                    cmap=cmap, alpha=0.35)
        ax.scatter(Z[:, 0], Z[:, 1], c=y, cmap=cmap, s=4, vmin=0, vmax=len(class_names) - 1)
        ax.set(title=f"{name} (2-D PCA)", xlabel="PC1", ylabel="PC2",
               xlim=xx[0, [0, -1]], ylim=yy[[0, -1], 0])
    fig.tight_layout()
    fig.savefig(out / "decision_boundaries_pca2d.png", dpi=160)
    plt.close(fig)


def tree_rules(cfg: Config, F, y, names, out, seed):
    path = cfg.path("artifacts") / "models" / cfg.code
    cand = sorted(path.glob("M3_tree_*.joblib"))
    if cand:
        pipe = joblib.load(cand[0])["model"]
        tree, src = pipe.named_steps["clf"], cand[0].stem
        used_names = list(np.array(names)[pipe.named_steps["select"].get_support()]) \
            if "select" in pipe.named_steps else names
    else:
        tree = DecisionTreeClassifier(max_depth=6, ccp_alpha=0.002, class_weight="balanced",
                                      random_state=seed).fit(StandardScaler().fit_transform(F), y)
        src, used_names = "fallback pruned tree (run --stage classical first)", names
    text = export_text(tree, feature_names=list(used_names), max_depth=4)
    (out / "tree_rules.txt").write_text(f"source: {src}\n(features are standardised)\n\n{text}", encoding="utf-8")
    fig, ax = plt.subplots(figsize=(22, 9))
    plot_tree(tree, max_depth=3, feature_names=list(used_names), class_names=cfg.class_names, filled=True,
              fontsize=7, ax=ax, impurity=True, proportion=True)
    fig.tight_layout()
    fig.savefig(out / "decision_tree.png", dpi=150)
    plt.close(fig)


def curse_of_dimensionality(F, y, cv, out, seed) -> pd.DataFrame:
    rows = []
    for n in [2, 5, 10, 20, 50, 100, 200, 500]:
        if n >= min(F.shape):
            break
        pipe = Pipeline([("s", StandardScaler()), ("p", PCA(n, random_state=seed)),
                         ("m", KNeighborsClassifier(9, weights="distance"))])
        _, _, va = learning_curve(pipe, F, y, cv=cv, train_sizes=[1.0], scoring="f1_macro", n_jobs=-1)
        rows.append({"space": "PCA components", "dims": n, "f1_macro": va.mean()})
    rng = np.random.default_rng(seed)
    for n in [10, 50, 200, 500, 1000, F.shape[1]]:
        cols = rng.choice(F.shape[1], min(n, F.shape[1]), replace=False)
        pipe = Pipeline([("s", StandardScaler()), ("m", KNeighborsClassifier(9, weights="distance"))])
        _, _, va = learning_curve(pipe, F[:, cols], y, cv=cv, train_sizes=[1.0], scoring="f1_macro", n_jobs=-1)
        rows.append({"space": "raw features (random subset)", "dims": len(cols), "f1_macro": va.mean()})
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for s, g in df.groupby("space"):
        ax.plot(g["dims"], g["f1_macro"], marker="o", label=s)
    ax.set(xscale="log", xlabel="dimensions", ylabel="KNN macro-F1", title="KNN vs dimensionality")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "knn_curse_of_dimensionality.png", dpi=160)
    plt.close(fig)
    return df


def coefficients_and_importances(F, y, names, out, class_names, seed):
    groups = feature_groups(names)
    lr = LogisticRegression(max_iter=4000, class_weight="balanced").fit(StandardScaler().fit_transform(F), y)
    rows = []
    for c, cname in enumerate(class_names):
        top = np.argsort(-np.abs(lr.coef_[c]))[:10]
        rows += [{"class": cname, "feature": names[i], "coef": lr.coef_[c, i]} for i in top]
    pd.DataFrame(rows).to_csv(out / "softmax_top_coefficients.csv", index=False)
    rf = RandomForestClassifier(300, class_weight="balanced_subsample", random_state=seed, n_jobs=-1).fit(F, y)
    imp = pd.Series(rf.feature_importances_, index=names)
    by_group = {g: float(imp.iloc[idx].sum()) for g, idx in groups.items()}
    pd.Series(by_group).sort_values(ascending=False).to_csv(out / "rf_importance_by_group.csv", header=["importance"])
    imp.sort_values(ascending=False).head(30).to_csv(out / "rf_top30_features.csv", header=["importance"])


def run_behaviour(cfg: Config, max_n: int = 4000) -> None:
    out = cfg.path("artifacts") / "taskB"
    out.mkdir(parents=True, exist_ok=True)
    F, y, keys, folds, names = load_feature_pool(cfg)
    Fs, ys, fs = _subsample(F, y, folds, max_n, cfg.seed)
    cv = PredefinedSplit(fs)
    learning_curves(Fs, ys, cv, out, cfg.seed)
    validation_curves(Fs, ys, cv, out, cfg.seed)
    decision_boundaries(Fs, ys, out, cfg.class_names, cfg.seed)
    tree_rules(cfg, F, y, names, out, cfg.seed)
    curse_of_dimensionality(Fs, ys, cv, out, cfg.seed).to_csv(out / "knn_curse_of_dimensionality.csv", index=False)
    coefficients_and_importances(F, y, names, out, cfg.class_names, cfg.seed)
    print(f"[taskB] behaviour figures -> {out}")
