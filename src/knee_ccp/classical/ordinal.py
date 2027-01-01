"""Ordinal treatments of KL grades (P1 must-explore: ordinal vs nominal)."""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVR


class FrankHallOrdinal(BaseEstimator, ClassifierMixin):
    """Frank & Hall (2001): K-1 binary models for P(y > k); class probabilities by differencing."""

    def __init__(self, C: float = 1.0, base=None):
        self.C = C
        self.base = base

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        base = self.base if self.base is not None else LogisticRegression(max_iter=3000, class_weight="balanced")
        self.models_ = []
        for k in self.classes_[:-1]:
            m = clone(base).set_params(C=self.C)
            m.fit(X, (y > k).astype(int))
            self.models_.append(m)
        return self

    def predict_proba(self, X):
        gt = np.column_stack([m.predict_proba(X)[:, 1] for m in self.models_])  # P(y > k)
        gt = np.minimum.accumulate(gt, axis=1)  # enforce monotonic cumulative probabilities
        K = len(self.classes_)
        p = np.empty((X.shape[0], K))
        p[:, 0] = 1 - gt[:, 0]
        for k in range(1, K - 1):
            p[:, k] = gt[:, k - 1] - gt[:, k]
        p[:, -1] = gt[:, -1]
        p = np.clip(p, 1e-9, None)
        return p / p.sum(1, keepdims=True)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]


class RegressionThreshold(BaseEstimator, ClassifierMixin):
    """Treat KL as a number: SVR then round. Soft probabilities from a Gaussian around the prediction."""

    def __init__(self, C: float = 1.0, sigma: float = 0.5):
        self.C = C
        self.sigma = sigma

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.reg_ = SVR(C=self.C, gamma="scale").fit(X, y.astype(float))
        return self

    def predict_proba(self, X):
        r = self.reg_.predict(X)[:, None]
        logits = -((r - self.classes_[None, :]) ** 2) / (2 * self.sigma ** 2)
        e = np.exp(logits - logits.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)

    def predict(self, X):
        r = np.clip(np.rint(self.reg_.predict(X)), self.classes_.min(), self.classes_.max())
        return r.astype(int)
