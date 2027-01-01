"""Task A analyses: scaling study, feature selection comparison, PCA, t-SNE, clustering vs labels.

Every learned step (scaler, selector, PCA) is fitted inside the training part of each outer fold.
PCA / t-SNE / clustering *figures* are descriptive and use the train+val pool only (never test/external).
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, SelectFromModel, SelectKBest, f_classif, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, f1_score, normalized_mutual_info_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC, LinearSVC

from knee_ccp.classical.models import make_logreg
from knee_ccp.core.config import Config
from knee_ccp.features.image_features import feature_groups
from knee_ccp.features.store import load_feature_pool


def _fold_scores(pipe, F, y, folds) -> np.ndarray:
    scores = []
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        pipe.fit(F[tr], y[tr])
        scores.append(f1_score(y[te], pipe.predict(F[te]), average="macro"))
    return np.array(scores)


def scaling_study(F, y, folds, seed) -> pd.DataFrame:
    scalers = {"none": "passthrough", "standard": StandardScaler(), "minmax": MinMaxScaler()}
    models = {
        "KNN (k=9)": KNeighborsClassifier(9),
        "SVM-RBF": SVC(C=10, gamma="scale", class_weight="balanced"),
        "MLP": MLPClassifier((128,), max_iter=300, early_stopping=True, random_state=seed),
    }
    rows = []
    for mname, m in models.items():
        for sname, s in scalers.items():
            sc = _fold_scores(Pipeline([("scale", s), ("clf", m)]), F, y, folds)
            rows.append({"model": mname, "scaling": sname, "f1_macro_mean": sc.mean(), "f1_macro_sd": sc.std()})
    return pd.DataFrame(rows)


def selection_study(F, y, folds, names, seed, k: int = 100) -> pd.DataFrame:
    base = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced")
    selectors = {
        "all features": "passthrough",
        "filter: ANOVA F": SelectKBest(f_classif, k=k),
        "filter: mutual information": SelectKBest(lambda X, Y: mutual_info_classif(X, Y, random_state=seed), k=k),
        "wrapper: RFE (linear SVM)": RFE(LinearSVC(C=0.1, dual=False, max_iter=5000), n_features_to_select=k,
                                         step=0.1),
        "embedded: L1 softmax": SelectFromModel(
            make_logreg("l1", C=0.1, class_weight=None), max_features=k),
        "embedded: random forest": SelectFromModel(
            RandomForestClassifier(300, random_state=seed, n_jobs=-1), max_features=k, threshold=-np.inf),
    }
    groups = feature_groups(names)
    rows = []
    for sname, sel in selectors.items():
        pipe = Pipeline([("scale", StandardScaler()), ("sel", sel), ("clf", base)])
        sc = _fold_scores(pipe, F, y, folds)
        comp = ""
        if sel != "passthrough":  # group composition of the features picked on the last fold
            mask = pipe.named_steps["sel"].get_support()
            comp = ", ".join(f"{g}:{int(mask[idx].sum())}" for g, idx in groups.items() if mask[idx].sum())
        rows.append({"method": sname, "n_features": k if sel != "passthrough" else F.shape[1],
                     "f1_macro_mean": sc.mean(), "f1_macro_sd": sc.std(), "groups_selected": comp})
    return pd.DataFrame(rows)


def pca_study(F, y, out_dir, class_names, seed) -> dict:
    Z = StandardScaler().fit_transform(F)
    pca = PCA(random_state=seed).fit(Z)
    cum = np.cumsum(pca.explained_variance_ratio_)
    need = {f"{int(t * 100)}%": int(np.searchsorted(cum, t) + 1) for t in (0.90, 0.95, 0.99)}
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    n = min(60, len(cum))
    ax[0].bar(range(1, n + 1), pca.explained_variance_ratio_[:n], color="#4C72B0")
    ax[0].set(title="Scree plot", xlabel="Principal component", ylabel="Explained variance ratio")
    ax[1].plot(range(1, len(cum) + 1), cum, color="#4C72B0")
    for t, c in zip((0.90, 0.95, 0.99), ("#888", "#555", "#222")):
        ax[1].axhline(t, ls="--", lw=0.8, color=c)
        ax[1].annotate(f"{int(t*100)}%: {need[f'{int(t*100)}%']} PCs", (need[f"{int(t*100)}%"], t),
                       textcoords="offset points", xytext=(6, -12), fontsize=8)
    ax[1].set(title="Cumulative explained variance", xlabel="Components", ylabel="Cumulative ratio", ylim=(0, 1.01))
    fig.tight_layout()
    fig.savefig(out_dir / "pca_scree_cumulative.png", dpi=160)
    plt.close(fig)
    P2 = pca.transform(Z)[:, :2]
    _scatter(P2, y, class_names, "PCA: first two components", out_dir / "pca_2d.png")
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(Z), size=min(2500, len(Z)), replace=False)
    Zp = PCA(n_components=min(50, Z.shape[1]), random_state=seed).fit_transform(Z[idx])
    T = TSNE(n_components=2, perplexity=min(30, max(5, len(idx) // 10)), random_state=seed, init="pca").fit_transform(Zp)
    _scatter(T, y[idx], class_names, "t-SNE (visualisation only)", out_dir / "tsne_2d.png")
    return {"components_needed": need, "pc1_pc2_variance": float(cum[1])}


def _scatter(P, y, class_names, title, path):
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    cmap = plt.get_cmap("viridis", len(class_names))
    for c, name in enumerate(class_names):
        m = y == c
        ax.scatter(P[m, 0], P[m, 1], s=6, alpha=0.6, color=cmap(c), label=name)
    ax.set(title=title, xlabel="dim 1", ylabel="dim 2")
    ax.legend(markerscale=3, fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def clustering_study(F, y, out_dir, seed, n_classes) -> pd.DataFrame:
    Z = StandardScaler().fit_transform(F)
    Zp = PCA(n_components=0.95, random_state=seed).fit_transform(Z)
    rows = []
    sil_sample = min(3000, len(Zp))
    for k in range(2, 11):
        km = KMeans(k, n_init=10, random_state=seed).fit(Zp)
        rows.append({"algorithm": "k-means", "k": k,
                     "silhouette": silhouette_score(Zp, km.labels_, sample_size=sil_sample, random_state=seed),
                     "ARI_vs_KL": adjusted_rand_score(y, km.labels_), "NMI_vs_KL": normalized_mutual_info_score(y, km.labels_)})
        gm = GaussianMixture(k, covariance_type="diag", random_state=seed).fit(Zp)
        lab = gm.predict(Zp)
        rows.append({"algorithm": "GMM (diag)", "k": k,
                     "silhouette": silhouette_score(Zp, lab, sample_size=sil_sample, random_state=seed),
                     "ARI_vs_KL": adjusted_rand_score(y, lab), "NMI_vs_KL": normalized_mutual_info_score(y, lab)})
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for alg, g in df.groupby("algorithm"):
        ax.plot(g["k"], g["ARI_vs_KL"], marker="o", label=f"{alg} ARI")
    ax.axvline(n_classes, ls="--", lw=0.8, color="#666")
    ax.set(title="Clusters vs KL grade (ARI)", xlabel="k", ylabel="Adjusted Rand index")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "clustering_ari.png", dpi=160)
    plt.close(fig)
    return df


def run_task_a(cfg: Config) -> dict:
    out = cfg.path("artifacts") / "taskA"
    out.mkdir(parents=True, exist_ok=True)
    F, y, keys, folds, names = load_feature_pool(cfg)
    counts = pd.Series(y).value_counts().sort_index()
    counts.rename("n").to_frame().to_csv(out / "class_distribution.csv")
    res = {"n_samples": len(y), "n_features": F.shape[1], "class_counts": counts.to_dict()}
    scaling = scaling_study(F, y, folds, cfg.seed)
    scaling.to_csv(out / "scaling_study.csv", index=False)
    sel = selection_study(F, y, folds, names, cfg.seed)
    sel.to_csv(out / "feature_selection.csv", index=False)
    res["pca"] = pca_study(F, y, out, cfg.class_names, cfg.seed)
    clus = clustering_study(F, y, out, cfg.seed, cfg.n_classes)
    clus.to_csv(out / "clustering.csv", index=False)
    md = ["# Task A results (auto-generated)", "", f"Samples: {len(y)} | features: {F.shape[1]}", "",
          "## Class distribution", counts.to_frame("n").to_markdown(), "",
          "## Scaling study (macro-F1, outer folds)", scaling.to_markdown(index=False, floatfmt=".3f"), "",
          "## Feature selection", sel.to_markdown(index=False, floatfmt=".3f"), "",
          "## PCA", f"Components needed: {res['pca']['components_needed']}", "",
          "## Clustering (k = number of KL grades shown)",
          clus[clus["k"] == cfg.n_classes].to_markdown(index=False, floatfmt=".3f")]
    (out / "task_a_summary.md").write_text("\n".join(md), encoding="utf-8")
    return res
