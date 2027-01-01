"""Pipeline builders for M-1..M-6 + ordinal variants. Every learned step lives inside the pipeline.

Pipeline shape:  scale -> [select] -> [pca] -> [smote] -> clf
  * "select" (SelectKBest ANOVA-F, k=200) is used for the "selected features" runs (B.1: raw vs selected)
  * SMOTE is applied to KNN only (no class_weight option); imblearn fits it on training folds only
"""
from __future__ import annotations

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from knee_ccp.classical.ordinal import FrankHallOrdinal, RegressionThreshold

def _sk_version() -> tuple[int, int]:
    import sklearn
    return tuple(int(x) for x in sklearn.__version__.split(".")[:2])


def make_logreg(kind: str = "l2", **kw) -> LogisticRegression:
    """Version-safe softmax regression. scikit-learn >= 1.8 deprecates `penalty` in favour of `l1_ratio`."""
    kw.setdefault("max_iter", 5000)
    kw.setdefault("class_weight", "balanced")
    new_api = _sk_version() >= (1, 8)
    if kind == "l2":
        return LogisticRegression(solver="lbfgs", **kw) if new_api else LogisticRegression(penalty="l2", **kw)
    if kind in ("l1", "elasticnet"):  # saga: a looser tolerance keeps ~2k-feature fits to minutes, not hours
        kw.setdefault("tol", 1e-3)
        kw["max_iter"] = min(kw["max_iter"], 1000)
    if kind == "l1":
        return LogisticRegression(solver="saga", l1_ratio=1.0, **kw) if new_api else \
            LogisticRegression(penalty="l1", solver="saga", **kw)
    if kind == "elasticnet":
        kw.setdefault("l1_ratio", 0.5)
        return LogisticRegression(solver="saga", **kw) if new_api else \
            LogisticRegression(penalty="elasticnet", solver="saga", **kw)
    raise ValueError(kind)


FAMILY = {"M1": "M-1 Softmax", "M2": "M-2 KNN", "M3": "M-3 Decision tree", "M4": "M-4 SVM",
          "M5": "M-5 PCA pipeline", "M6": "M-6 Ensemble", "ORD": "Ordinal study"}


def _clf(variant: str, seed: int):
    v = variant
    if v == "M1_softmax_l2":
        return make_logreg("l2")
    if v == "M1_softmax_l1":
        return make_logreg("l1")
    if v == "M1_softmax_elasticnet":
        return make_logreg("elasticnet")
    if v.startswith("M2_knn_"):
        return KNeighborsClassifier(metric=v.split("_")[-1], algorithm="brute" if v.endswith("cosine") else "auto")
    if v.startswith("M3_tree_"):
        return DecisionTreeClassifier(criterion=v.split("_")[-1], class_weight="balanced", random_state=seed)
    if v == "M4_svm_linear":
        return OneVsRestClassifier(SVC(kernel="linear", class_weight="balanced"))
    if v == "M4_svm_poly":
        return OneVsRestClassifier(SVC(kernel="poly", class_weight="balanced"))
    if v == "M4_svm_rbf":
        return OneVsRestClassifier(SVC(kernel="rbf", class_weight="balanced"))
    if v == "M4_svm_rbf_ovo":
        return SVC(kernel="rbf", class_weight="balanced", decision_function_shape="ovo")
    if v == "M5_pca_softmax":
        return LogisticRegression(max_iter=5000, class_weight="balanced")
    if v == "M5_pca_knn":
        return KNeighborsClassifier()
    if v == "M5_pca_svm":
        return SVC(kernel="rbf", class_weight="balanced")
    if v == "M6_random_forest":
        return RandomForestClassifier(class_weight="balanced_subsample", random_state=seed, n_jobs=-1)
    if v == "M6_xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(tree_method="hist", eval_metric="mlogloss", random_state=seed, n_jobs=-1)
    if v == "ORD_frank_hall_softmax":
        return FrankHallOrdinal()
    if v == "ORD_regression_threshold_svr":
        return RegressionThreshold()
    raise KeyError(f"unknown variant {variant}")


def build(variant: str, grid: dict, seed: int, selected: bool = False, k_select: int = 200):
    steps = [("scale", StandardScaler())]
    if selected:
        steps.append(("select", SelectKBest(f_classif, k=k_select)))
    if variant.startswith("M5_"):
        steps.append(("pca", PCA(svd_solver="full", random_state=seed)))
    if variant.startswith(("M2_", "M5_pca_knn")):
        steps.append(("smote", SMOTE(random_state=seed)))
    clf = _clf(variant, seed)
    steps.append(("clf", clf))
    grid = dict(grid or {})
    if isinstance(clf, OneVsRestClassifier):  # route clf__C -> clf__estimator__C
        grid = {k.replace("clf__", "clf__estimator__"): v for k, v in grid.items()}
    return Pipeline(steps), grid


def enable_proba(pipe):
    """SVMs are tuned without Platt scaling (fast); probabilities are switched on for the outer refit."""
    clf = pipe.named_steps["clf"]
    inner = clf.estimator if isinstance(clf, OneVsRestClassifier) else clf
    if isinstance(inner, SVC):
        inner.set_params(probability=True)
    return pipe


def family(variant: str) -> str:
    return FAMILY[variant.split("_")[0]]
