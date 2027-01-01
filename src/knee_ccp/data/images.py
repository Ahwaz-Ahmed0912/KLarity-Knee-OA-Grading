"""Image preprocessing + a cached uint8 array per split (fast reloads for every model)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from knee_ccp.core.config import Config
from knee_ccp.data.manifest import load_manifest, read_gray
from knee_ccp.data.splits import load_splits


def preprocess(gray: np.ndarray, size: int, clahe: bool = False) -> np.ndarray:
    """Grayscale uint8 -> square size x size. Pads to square first so the aspect ratio is preserved."""
    h, w = gray.shape
    if h != w:
        s = max(h, w)
        pad = np.zeros((s, s), dtype=gray.dtype)
        pad[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = gray
        gray = pad
    img = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    if clahe:
        img = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)
    return img


def _cache_path(cfg: Config, part: str, size: int, clahe: bool) -> Path:
    return cfg.path("processed") / f"{cfg.code}_{part}_{size}{'_clahe' if clahe else ''}.npz"


def build_cache(cfg: Config, size: int | None = None, clahe: bool | None = None) -> dict[str, Path]:
    size = int(size or cfg.get("project.image.size", 224))
    clahe = bool(cfg.get("project.image.clahe", False) if clahe is None else clahe)
    split = load_splits(cfg)
    man = pd.concat([load_manifest(cfg, "K3")] +
                    ([load_manifest(cfg, "K4")] if split["external"] else []), ignore_index=True)
    man = man.set_index("key")
    out = {}
    for part in ("train", "val", "test", "external"):
        keys = split[part]
        if not keys:
            continue
        X = np.zeros((len(keys), size, size), dtype=np.uint8)
        for i, k in enumerate(tqdm(keys, desc=f"cache {part} {size}px", leave=False)):
            X[i] = preprocess(read_gray(cfg.root / man.at[k, "rel_path"]), size, clahe)
        y = man.loc[keys, "label_final"].to_numpy(dtype=np.int64)
        p = _cache_path(cfg, part, size, clahe)
        np.savez_compressed(p, X=X, y=y, keys=np.array(keys))
        out[part] = p
    return out


def load_cache(cfg: Config, part: str, size: int | None = None, clahe: bool | None = None):
    size = int(size or cfg.get("project.image.size", 224))
    clahe = bool(cfg.get("project.image.clahe", False) if clahe is None else clahe)
    p = _cache_path(cfg, part, size, clahe)
    if not p.exists():
        build_cache(cfg, size, clahe)
    d = np.load(p, allow_pickle=False)
    return d["X"], d["y"], d["keys"].astype(str)


def load_pool(cfg: Config, size: int | None = None):
    """train + val concatenated (the nested-CV pool) with the frozen outer-fold index per sample."""
    Xtr, ytr, ktr = load_cache(cfg, "train", size)
    Xva, yva, kva = load_cache(cfg, "val", size)
    X = np.concatenate([Xtr, Xva])
    y = np.concatenate([ytr, yva])
    keys = np.concatenate([ktr, kva])
    folds = np.array([load_splits(cfg)["outer_folds"][k] for k in keys])
    return X, y, keys, folds
