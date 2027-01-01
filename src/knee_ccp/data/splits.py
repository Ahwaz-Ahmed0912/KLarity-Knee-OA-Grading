"""Freeze subject-safe splits once, with a checksum, so every model sees exactly the same images.

splits/<P>.json:
  train / val / test : K3 keys (published split, or a subject-grouped re-split if IDs show overlap)
  external           : K4 keys (never used for training, tuning or thresholds)
  outer_folds        : fold index per key of the train+val pool (outer loop of nested CV)
  checksum           : sha256 of the sorted key lists -- logged with every run
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split

from knee_ccp.core.config import Config
from knee_ccp.core.utils import read_json, sha256_text, write_json
from knee_ccp.data.manifest import load_manifest


def _checksum(split: dict) -> str:
    payload = {k: sorted(split[k]) for k in ("train", "val", "test", "external")}
    payload["outer_folds"] = sorted(split["outer_folds"].items())
    return sha256_text(json.dumps(payload, sort_keys=True))


def _resplit_by_subject(k3: pd.DataFrame, seed: int) -> pd.DataFrame:
    """70/10/20 split with all images of one subject in one part (used only if published split leaks)."""
    k3 = k3.copy()
    k3["group"] = k3["subject_id"].fillna(k3["key"])
    subj = k3.groupby("group")["label_final"].max().reset_index()
    tr, te = train_test_split(subj, test_size=0.2, stratify=subj["label_final"], random_state=seed)
    tr, va = train_test_split(tr, test_size=0.125, stratify=tr["label_final"], random_state=seed)
    m = {**{g: "train" for g in tr["group"]}, **{g: "val" for g in va["group"]}, **{g: "test" for g in te["group"]}}
    k3["split"] = k3["group"].map(m)
    return k3


def make_splits(cfg: Config) -> dict:
    seed = cfg.seed
    k3 = load_manifest(cfg, "K3")
    if not cfg.get("problem.k3.include_auto_test", False):
        k3 = k3[k3["split"] != "auto_test"]
    if not cfg.get("problem.k3.use_published_split", True):
        k3 = _resplit_by_subject(k3, seed)
    try:
        k4 = load_manifest(cfg, "K4")
    except FileNotFoundError:
        k4 = pd.DataFrame(columns=["key"])
    pool = k3[k3["split"].isin(["train", "val"])].reset_index(drop=True)
    y = pool["label_final"].to_numpy()
    k = int(cfg.get("project.cv.outer_folds", 5))
    has_groups = pool["subject_id"].notna().mean() > 0.5
    if has_groups:
        groups = pool["subject_id"].fillna(pool["key"]).to_numpy()
        splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
        it = splitter.split(np.zeros(len(y)), y, groups)
    else:
        it = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed).split(np.zeros(len(y)), y)
    folds = np.empty(len(y), dtype=int)
    for f, (_, te_idx) in enumerate(it):
        folds[te_idx] = f
    split = {
        "problem": cfg.code,
        "seed": seed,
        "grouped_by_subject": bool(has_groups),
        "train": k3.loc[k3["split"] == "train", "key"].tolist(),
        "val": k3.loc[k3["split"] == "val", "key"].tolist(),
        "test": k3.loc[k3["split"] == "test", "key"].tolist(),
        "external": k4["key"].tolist(),
        "outer_folds": dict(zip(pool["key"], folds.tolist())),
    }
    split["checksum"] = _checksum(split)
    write_json(split, cfg.path("splits") / f"{cfg.code}.json")
    if cfg.problem.get("semi"):
        write_json(make_label_fractions(cfg, pool), cfg.path("splits") / f"{cfg.code}_label_fractions.json")
    return split


def make_label_fractions(cfg: Config, pool: pd.DataFrame) -> dict:
    """P2: for each fraction and repeat, which train-pool keys keep their label (stratified)."""
    out = {}
    for frac in cfg.problem["semi"]["label_fractions"]:
        for r in range(int(cfg.problem["semi"]["repeats"])):
            if frac >= 1.0:
                keys = pool["key"].tolist()
            else:
                n_cls = pool["label_final"].nunique()
                n_lab = min(len(pool) - n_cls, max(int(round(frac * len(pool))), 2 * n_cls))  # >= 2 per class
                keys, _ = train_test_split(pool["key"], train_size=n_lab, stratify=pool["label_final"],
                                           random_state=cfg.seed + r)
                keys = list(keys)
            out[f"{frac:.2f}_r{r}"] = sorted(keys)
            if frac >= 1.0:
                break
    return out


def load_splits(cfg: Config) -> dict:
    split = read_json(cfg.path("splits") / f"{cfg.code}.json")
    if _checksum(split) != split["checksum"]:
        raise RuntimeError("Split file was edited after freezing (checksum mismatch). Regenerate with --stage split.")
    return split


def check_no_overlap(split: dict, manifest: pd.DataFrame | None = None) -> None:
    """Raise if a key (or a subject, when IDs exist) sits in more than one of train/val/test/external."""
    parts = ("train", "val", "test", "external")
    for i, a in enumerate(parts):
        for b in parts[i + 1:]:
            inter = set(split[a]) & set(split[b])
            if inter:
                raise AssertionError(f"{len(inter)} keys in both {a} and {b}")
    if manifest is not None and manifest["subject_id"].notna().mean() > 0.5:
        sid = manifest.set_index("key")["subject_id"]
        seen: dict[str, str] = {}
        for p in ("train", "val", "test"):
            for k in split[p]:
                s = sid.get(k)
                if isinstance(s, str):
                    if s in seen and seen[s] != p:
                        raise AssertionError(f"subject {s} in both {seen[s]} and {p}")
                    seen.setdefault(s, p)
