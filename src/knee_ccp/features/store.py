"""Compute once, cache, reload: handcrafted feature matrices per split."""
from __future__ import annotations

import numpy as np

from knee_ccp.core.config import Config
from knee_ccp.data.images import load_cache
from knee_ccp.data.splits import load_splits
from knee_ccp.features.image_features import extract


def feature_path(cfg: Config, part: str):
    return cfg.path("processed") / f"{cfg.code}_features_{part}.npz"


def build_features(cfg: Config) -> None:
    size = int(cfg.get("project.image.feature_size", 128))
    for part in ("train", "val", "test", "external"):
        try:
            X, y, keys = load_cache(cfg, part)
        except Exception:
            continue
        F, names = extract(X, size=size, n_jobs=int(cfg.get("project.compute.n_jobs", -1)))
        np.savez_compressed(feature_path(cfg, part), F=F, y=y, keys=keys, names=np.array(names))
        print(f"[features] {part}: {F.shape}")


def load_features(cfg: Config, part: str):
    p = feature_path(cfg, part)
    if not p.exists():
        build_features(cfg)
    d = np.load(p, allow_pickle=False)
    return d["F"], d["y"], d["keys"].astype(str), [str(n) for n in d["names"]]


def load_feature_pool(cfg: Config):
    Ftr, ytr, ktr, names = load_features(cfg, "train")
    Fva, yva, kva, _ = load_features(cfg, "val")
    F = np.concatenate([Ftr, Fva])
    y = np.concatenate([ytr, yva])
    keys = np.concatenate([ktr, kva])
    folds = np.array([load_splits(cfg)["outer_folds"][k] for k in keys])
    return F, y, keys, folds, names
