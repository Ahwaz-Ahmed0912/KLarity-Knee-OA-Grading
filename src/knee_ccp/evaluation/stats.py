"""Statistical comparison of classifiers (Task D.2): McNemar, Dietterich 5x2cv paired t-test,
Friedman + Nemenyi post-hoc and a critical-difference diagram (Demsar, 2006)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold


def mcnemar(y, pred_a, pred_b) -> dict:
    """Paired test on the same test samples. Exact binomial when discordant pairs < 25, else chi2 (corrected)."""
    a_ok, b_ok = pred_a == y, pred_b == y
    b = int(np.sum(a_ok & ~b_ok))  # A right, B wrong
    c = int(np.sum(~a_ok & b_ok))  # A wrong, B right
    if b + c == 0:
        return {"b": b, "c": c, "statistic": 0.0, "p_value": 1.0, "method": "no discordant pairs"}
    if b + c < 25:
        p = stats.binomtest(min(b, c), b + c, 0.5).pvalue
        return {"b": b, "c": c, "statistic": float(min(b, c)), "p_value": float(p), "method": "exact binomial"}
    chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    return {"b": b, "c": c, "statistic": float(chi2), "p_value": float(stats.chi2.sf(chi2, 1)),
            "method": "chi-square, continuity-corrected"}


def mcnemar_matrix(y, preds: dict[str, np.ndarray]) -> pd.DataFrame:
    names = list(preds)
    M = pd.DataFrame(np.nan, index=names, columns=names)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            M.loc[a, b] = M.loc[b, a] = mcnemar(y, preds[a], preds[b])["p_value"]
    return M


def five_by_two_cv_ttest(est_a, est_b, X, y, seed: int = 0, scorer=None) -> dict:
    """Dietterich (1998). 5 replications of 2-fold CV; t = p_1^(1) / sqrt(mean_i s_i^2), 5 d.o.f.
    scorer(y_true, y_pred) -> score; differences are on error rate (1 - accuracy) by default."""
    from sklearn.metrics import accuracy_score
    scorer = scorer or (lambda yt, yp: 1 - accuracy_score(yt, yp))
    diffs, variances = [], []
    for r in range(5):
        cv = StratifiedKFold(2, shuffle=True, random_state=seed + r)
        d = []
        for tr, te in cv.split(X, y):
            ea = scorer(y[te], clone(est_a).fit(X[tr], y[tr]).predict(X[te]))
            eb = scorer(y[te], clone(est_b).fit(X[tr], y[tr]).predict(X[te]))
            d.append(ea - eb)
        mean = (d[0] + d[1]) / 2
        variances.append((d[0] - mean) ** 2 + (d[1] - mean) ** 2)
        diffs.append(d)
    denom = np.sqrt(np.mean(variances))
    t = diffs[0][0] / denom if denom > 0 else 0.0
    p = 2 * stats.t.sf(abs(t), df=5)
    return {"t": float(t), "p_value": float(p), "mean_diff": float(np.mean(diffs))}


NEMENYI_Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164,
               11: 3.219, 12: 3.268, 13: 3.313, 14: 3.354, 15: 3.391, 16: 3.426, 17: 3.458, 18: 3.489,
               19: 3.517, 20: 3.544}


def friedman_nemenyi(scores: pd.DataFrame) -> dict:
    """scores: rows = blocks (outer folds), columns = models, higher is better."""
    k, n = scores.shape[1], scores.shape[0]
    chi2, p = stats.friedmanchisquare(*[scores[c].to_numpy() for c in scores.columns])
    ranks = scores.rank(axis=1, ascending=False).mean().sort_values()
    try:  # exact critical value of the studentized range, infinite d.o.f.
        q = float(stats.studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2))
    except Exception:
        q = NEMENYI_Q05.get(k, 3.544)
    cd = q * np.sqrt(k * (k + 1) / (6.0 * n))
    try:
        import scikit_posthocs as sp
        nem = sp.posthoc_nemenyi_friedman(scores.to_numpy())
        nem.index = nem.columns = scores.columns
    except Exception:
        nem = None
    return {"chi2": float(chi2), "p_value": float(p), "avg_ranks": ranks, "cd": float(cd), "k": k, "n": n,
            "nemenyi_p": nem}


def cd_diagram(avg_ranks: pd.Series, cd: float, path, title="Critical-difference diagram (Nemenyi, alpha=0.05)"):
    """Classic Demsar-style diagram: models on a rank axis; bars join models whose ranks differ by < CD."""
    names, r = list(avg_ranks.index), avg_ranks.to_numpy()
    k = len(r)
    lo, hi = 1, max(k, int(np.ceil(r.max())))
    fig_h = 1.6 + 0.28 * k
    fig, ax = plt.subplots(figsize=(10, fig_h))
    ax.set_xlim(lo - 0.3, hi + 0.3)
    ax.set_ylim(0, fig_h)
    ax.invert_xaxis()
    ax.axis("off")
    y_axis = fig_h - 0.6
    ax.hlines(y_axis, lo, hi, color="k", lw=1)
    for t in range(lo, hi + 1):
        ax.vlines(t, y_axis, y_axis + 0.1, color="k", lw=1)
        ax.text(t, y_axis + 0.18, str(t), ha="center", fontsize=8)
    ax.hlines(y_axis + 0.45, lo, lo + cd, color="#C44E52", lw=2)
    ax.text(lo + cd / 2, y_axis + 0.52, f"CD = {cd:.2f}", ha="center", fontsize=8, color="#C44E52")
    half = int(np.ceil(k / 2))
    for i, (nme, rk) in enumerate(zip(names, r)):
        left = i < half
        yy = y_axis - 0.35 - 0.28 * (i if left else i - half)
        xx = lo - 0.25 if left else hi + 0.25
        ax.plot([rk, rk, xx], [y_axis, yy, yy], color="#333", lw=0.8)
        ax.text(xx, yy, f"{nme} ({rk:.2f})", ha="right" if left else "left", va="center", fontsize=8)
    # cliques: maximal runs of models within CD
    order = np.argsort(r)
    rs = r[order]
    cliques = []
    for i in range(k):
        j = i
        while j + 1 < k and rs[j + 1] - rs[i] < cd:
            j += 1
        if j > i and not any(a <= i and j <= b for a, b in cliques):
            cliques.append((i, j))
    for n_c, (i, j) in enumerate(cliques):
        yy = y_axis - 0.12 - 0.08 * n_c
        ax.hlines(yy, rs[i] - 0.03, rs[j] + 0.03, color="#4C72B0", lw=3)
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)
