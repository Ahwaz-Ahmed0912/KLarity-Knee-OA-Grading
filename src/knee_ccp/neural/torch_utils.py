"""Device selection, class weights and the CORAL ordinal head shared by the MLP and CNNs."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def get_device(pref: str = "auto") -> torch.device:
    if pref == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if pref == "cuda":
        raise RuntimeError("CUDA requested but not available. On an RTX 50-series GPU install the cu128 build: "
                           "pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128")
    return torch.device("cpu")


def class_weights(y: np.ndarray, n_classes: int) -> torch.Tensor:
    counts = np.bincount(y, minlength=n_classes).astype(float)
    w = counts.sum() / (n_classes * np.maximum(counts, 1))
    return torch.tensor(w, dtype=torch.float32)


class CoralHead(nn.Module):
    """CORAL (Cao et al., 2020): one shared weight vector + K-1 ordered biases -> P(y > k)."""

    def __init__(self, in_features: int, n_classes: int):
        super().__init__()
        self.fc = nn.Linear(in_features, 1, bias=False)
        self.bias = nn.Parameter(torch.arange(n_classes - 1, 0, -1).float() / (n_classes - 1))

    def forward(self, x):
        return self.fc(x) + self.bias  # (N, K-1) logits of P(y > k)


def coral_loss(logits: torch.Tensor, y: torch.Tensor, n_classes: int, weights: torch.Tensor | None = None):
    levels = (y[:, None] > torch.arange(n_classes - 1, device=y.device)[None, :]).float()
    loss = nn.functional.binary_cross_entropy_with_logits(logits, levels, reduction="none").sum(1)
    if weights is not None:
        loss = loss * weights[y]
    return loss.mean()


def coral_to_proba(logits: torch.Tensor) -> torch.Tensor:
    gt = torch.sigmoid(logits)                      # P(y > k), k = 0..K-2
    gt = torch.cummin(gt, dim=1).values             # monotone
    ones = torch.ones_like(gt[:, :1])
    zeros = torch.zeros_like(gt[:, :1])
    cum = torch.cat([ones, gt, zeros], dim=1)       # P(y > -1) = 1 ... P(y > K-1) = 0
    p = (cum[:, :-1] - cum[:, 1:]).clamp_min(1e-9)
    return p / p.sum(1, keepdim=True)


def n_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def safe_split(idx, y, test_size, seed):
    """Stratified split when every class has >= 2 members, otherwise a plain random split."""
    from sklearn.model_selection import train_test_split
    counts = np.bincount(y[idx]) if len(idx) else np.array([0])
    strat = y[idx] if counts[counts > 0].min() >= 2 else None
    return train_test_split(idx, test_size=test_size, stratify=strat, random_state=seed)
