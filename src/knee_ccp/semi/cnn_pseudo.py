"""P2: CNN pseudo-labelling. Train on the labelled subset, label confident unlabelled pool images
(max probability >= threshold), retrain on labelled + pseudo-labelled, score the locked test set."""
from __future__ import annotations

import numpy as np

from knee_ccp.core.config import Config
from knee_ccp.data.images import load_cache, load_pool
from knee_ccp.neural.cnn import predict_proba, train_model
from knee_ccp.neural.torch_utils import get_device, safe_split


def cnn_pseudo_label(cfg: Config, labelled_mask: np.ndarray, arch: str = "resnet18",
                     epoch_scale: float = 1.0) -> dict[str, np.ndarray]:
    device = get_device(cfg.get("project.compute.device", "auto"))
    thr = float(cfg.problem["semi"]["pseudo_label_threshold"])
    X, y, keys, folds = load_pool(cfg)
    Xt, yt, _ = load_cache(cfg, "test")
    li = np.where(labelled_mask)[0]
    ui = np.where(~labelled_mask)[0]
    tr, va = safe_split(li, y, 0.15, cfg.seed)
    model, _ = train_model(arch, X[tr], y[tr], X[va], y[va], cfg, epoch_scale, "P2 supervised ")
    out = {f"cnn_supervised_{arch}": predict_proba(model, Xt, device)}
    if len(ui):
        pu = predict_proba(model, X[ui], device)
        conf = pu.max(1) >= thr
        Xp = np.concatenate([X[tr], X[ui][conf]])
        yp = np.concatenate([y[tr], pu[conf].argmax(1)])  # pseudo labels only; true labels of ui never used
        print(f"  [P2 pseudo-label] {conf.sum()} / {len(ui)} unlabelled images above {thr}")
        model2, _ = train_model(arch, Xp, yp, X[va], y[va], cfg, epoch_scale, "P2 pseudo ")
        out[f"cnn_pseudo_label_{arch}"] = predict_proba(model2, Xt, device)
    return out
