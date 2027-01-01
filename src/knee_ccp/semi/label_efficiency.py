"""P2: label-efficient grading. For 5/10/25/100 % labelled training data (3 stratified repeats each):
supervised-only baselines vs self-training (softmax, SVM), label spreading on a k-NN graph in PCA space,
cluster-then-label (k-means), and CNN pseudo-labelling. Scored on the locked K3 test set with fixed
hyper-parameters (nothing is tuned on it) -> QWK / macro-F1 / MCC vs label-fraction curves."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.semi_supervised import LabelSpreading, SelfTrainingClassifier
from sklearn.svm import SVC

from knee_ccp.core.config import Config
from knee_ccp.core.utils import log_run, read_json, set_seed
from knee_ccp.evaluation.metrics import compute_all
from knee_ccp.features.store import load_feature_pool, load_features

METRICS = ("qwk", "f1_macro", "mcc")


def _proba_full(model, X, K):
    p = model.predict_proba(X)
    if p.shape[1] == K:
        return p
    full = np.zeros((len(X), K))
    full[:, np.asarray(model.classes_, dtype=int)] = p
    return full


def classical_methods(Zl, yl, Zu, Zt, K, seed, thr) -> dict[str, np.ndarray]:
    """Return test probabilities per method. Z* are already scaled/PCA'd (fitted on unlabelled pool, no labels)."""
    out = {}
    lr = lambda: LogisticRegression(C=1.0, max_iter=4000, class_weight="balanced")  # noqa: E731
    svm = lambda: SVC(C=10, gamma="scale", probability=True, class_weight="balanced", random_state=seed)  # noqa: E731
    out["supervised_softmax"] = _proba_full(lr().fit(Zl, yl), Zt, K)
    out["supervised_svm"] = _proba_full(svm().fit(Zl, yl), Zt, K)
    out["supervised_knn"] = _proba_full(KNeighborsClassifier(min(15, len(yl)), weights="distance").fit(Zl, yl), Zt, K)
    if len(Zu):
        X = np.vstack([Zl, Zu])
        Y = np.concatenate([yl, -np.ones(len(Zu), dtype=int)])
        out["self_training_softmax"] = _proba_full(SelfTrainingClassifier(lr(), threshold=thr).fit(X, Y), Zt, K)
        out["self_training_svm"] = _proba_full(SelfTrainingClassifier(svm(), threshold=thr).fit(X, Y), Zt, K)
        ls = LabelSpreading(kernel="knn", n_neighbors=10, alpha=0.2, max_iter=100).fit(X, Y)
        out["label_spreading_knn_graph"] = _proba_full(ls, Zt, K)
        n_clusters = int(min(100, max(K, len(X) // 50)))
        km = KMeans(n_clusters, n_init=4, random_state=seed).fit(X)
        lab_l = km.labels_[: len(yl)]
        cluster_label = {}
        for c in range(n_clusters):
            members = yl[lab_l == c]
            if len(members):
                cluster_label[c] = np.bincount(members, minlength=K).argmax()
        Y_ctl = Y.copy()
        for i in range(len(yl), len(X)):
            c = km.labels_[i]
            if c in cluster_label:
                Y_ctl[i] = cluster_label[c]
        keep = Y_ctl >= 0
        out["cluster_then_label_kmeans"] = _proba_full(lr().fit(X[keep], Y_ctl[keep]), Zt, K)
    return out


def run_label_efficiency(cfg: Config, include_cnn: bool = False, cnn_arch: str = "resnet18",
                         epoch_scale: float = 1.0) -> pd.DataFrame:
    if not cfg.problem.get("semi"):
        raise SystemExit("label-efficiency study is defined for P2 only (configs/problems/P2.yaml)")
    set_seed(cfg.seed)
    K = cfg.n_classes
    out_dir = cfg.path("artifacts") / "taskP2"
    out_dir.mkdir(parents=True, exist_ok=True)
    F, y, keys, folds, names = load_feature_pool(cfg)
    Ft, yt, kt, _ = load_features(cfg, "test")
    # Unsupervised preprocessing on the pool features (no labels used, test never seen)
    sc = StandardScaler().fit(F)
    pca = PCA(50, random_state=cfg.seed).fit(sc.transform(F))
    Z, Zt = pca.transform(sc.transform(F)), pca.transform(sc.transform(Ft))
    fractions = read_json(cfg.path("splits") / f"{cfg.code}_label_fractions.json")
    thr = cfg.problem["semi"]["self_training_threshold"]
    rows = []
    key_index = {k: i for i, k in enumerate(keys)}
    for tag, lab_keys in fractions.items():
        frac, rep = float(tag.split("_r")[0]), int(tag.split("_r")[1])
        li = np.array([key_index[k] for k in lab_keys])
        mask = np.zeros(len(y), bool)
        mask[li] = True
        probs = classical_methods(Z[mask], y[mask], Z[~mask], Zt, K, cfg.seed + rep, thr)
        if include_cnn:
            from knee_ccp.semi.cnn_pseudo import cnn_pseudo_label
            probs.update(cnn_pseudo_label(cfg, mask, cnn_arch, epoch_scale))
        summary = []
        for method, p in probs.items():
            m = compute_all(yt, p, K)
            summary.append(f"{method}={m['qwk']:.3f}")
            rows.append({"method": method, "fraction": frac, "repeat": rep, **{k: m[k] for k in METRICS},
                         "n_labelled": int(mask.sum())})
            log_run(cfg.path("runs_csv"), problem=cfg.code, stage="semi", model=method, variant=tag,
                    fold="test", seed=cfg.seed + rep, metrics={k: m[k] for k in METRICS})
        print(f"[P2] fraction {frac:.2f} repeat {rep} (test QWK): " + ", ".join(summary))
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "label_efficiency.csv", index=False)
    plot_curves(df, out_dir)
    return df


def plot_curves(df: pd.DataFrame, out_dir) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    agg = df.groupby(["method", "fraction"])[list(METRICS)].agg(["mean", "std"]).reset_index()
    for ax, met in zip(axes, METRICS):
        for method, g in agg.groupby("method"):
            ls = "--" if method.startswith("supervised") else "-"
            ax.errorbar(g["fraction"] * 100, g[(met, "mean")], yerr=g[(met, "std")].fillna(0), marker="o",
                        ls=ls, capsize=3, label=method)
        ax.set(xscale="log", xlabel="% of training labels", ylabel=met, title=f"{met} vs label fraction")
        ax.set_xticks([5, 10, 25, 100], ["5", "10", "25", "100"])
    axes[-1].legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_dir / "label_efficiency_curves.png", dpi=160)
    plt.close(fig)
