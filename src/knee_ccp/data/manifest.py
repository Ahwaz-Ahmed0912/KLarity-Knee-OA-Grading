"""Build privacy-safe manifests (relative path, label, split, hashes) for K3 and K4."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from knee_ccp.core.config import Config
from knee_ccp.core.utils import sha256_file
from knee_ccp.data.discover import extract_archives, iter_images, parse_k3, parse_k4


def phash64(gray: np.ndarray) -> int:
    """64-bit DCT perceptual hash (robust to resize / mild intensity change)."""
    small = cv2.resize(gray.astype(np.float32), (32, 32), interpolation=cv2.INTER_AREA)
    d = cv2.dct(small)[:8, :8].flatten()
    bits = d > np.median(d[1:])
    return int("".join("1" if b else "0" for b in bits), 2)


def read_gray(path: Path) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)  # works with non-ASCII Windows paths
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY if img.shape[2] == 3 else cv2.COLOR_BGRA2GRAY)
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return img


def _scan(dataset: str, cfg: Config) -> pd.DataFrame:
    raw = cfg.path("raw") / dataset
    interim = cfg.path("interim") / dataset
    parser = parse_k3 if dataset == "K3" else parse_k4
    rows = []
    # If the user already unzipped into data/raw/<ds>, use those files; otherwise extract zips to interim.
    bases = [raw] if next(iter_images(raw), None) is not None else []
    if not bases:
        extract_archives(raw, interim)
        bases = [interim]
    for base in bases:
        roots = [base]
        if dataset == "K3":  # Chen release: scan only kneeKL<size>/ (skips kneeKL299, models/, DetKneeData/)
            want = f"kneeKL{int(cfg.get('project.image.size', 224))}"
            hits = [d for d in base.rglob(want) if d.is_dir()]
            roots = hits or roots
        for p in tqdm([q for r in roots for q in iter_images(r)], desc=f"scan {dataset}", leave=False):
            parsed = parser(p, base)
            img = read_gray(p)
            rows.append({
                "dataset": dataset,
                "key": parsed.path.relative_to(cfg.root).as_posix(),
                "rel_path": parsed.path.relative_to(cfg.root).as_posix(),
                "label": parsed.label,
                "split": parsed.split,
                "variant": parsed.variant,
                "expert": parsed.expert,
                "subject_id": parsed.subject_id,
                "side": parsed.side,
                "width": None if img is None else img.shape[1],
                "height": None if img is None else img.shape[0],
                "readable": img is not None,
                "sha256": sha256_file(p),
                "phash": None if img is None else f"{phash64(img):016x}",
                "parse_problem": parsed.problem,
            })
    return pd.DataFrame(rows)


def _choose_k3_variant(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """The K3 release can hold the same crops at several resolutions; keep exactly one variant."""
    variants = sorted(v for v in df["variant"].dropna().unique())
    if len(variants) <= 1:
        return df.assign(variant_selected=True)
    want = str(cfg.get("project.image.size", 224))
    chosen = next((v for v in variants if want in v), variants[0])
    return df.assign(variant_selected=df["variant"].eq(chosen))


def _apply_k4_policy(df: pd.DataFrame, policy: str) -> pd.DataFrame:
    df = df.copy()
    df["fname"] = df["rel_path"].str.split("/").str[-1]
    experts = sorted(df["expert"].dropna().unique())
    if len(experts) < 2:
        df["label_final"] = df["label"]
        df["k4_note"] = "single label set found"
        return df.drop(columns="fname")
    piv = df.pivot_table(index="fname", columns="expert", values="label", aggfunc="first")
    if policy in ("expert1", "expert2"):
        keep = df[df["expert"] == policy].copy()
        keep["label_final"] = keep["label"]
        keep["k4_note"] = policy
        return keep.drop(columns="fname")
    agree = piv.dropna()
    agree = agree[agree.nunique(axis=1) == 1]
    keep = df[(df["expert"] == experts[0]) & df["fname"].isin(agree.index)].copy()
    keep["label_final"] = keep["label"]
    keep["k4_note"] = f"agreement: {len(agree)}/{len(piv)} images where both experts gave the same grade"
    return keep.drop(columns="fname")


def build_manifests(cfg: Config) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    mdir = cfg.path("manifests")
    for ds in ("K3", "K4"):
        df = _scan(ds, cfg)
        if df.empty:
            print(f"[{ds}] no images found under data/raw/{ds} -- download it first (see docs/DATA_DOWNLOAD.md)")
            continue
        if ds == "K3":
            df = _choose_k3_variant(df, cfg)
            df["label_final"] = df["label"]
        else:
            df = _apply_k4_policy(df, cfg.get("problem.k4.label_policy", "agreement"))
            df["variant_selected"] = True
            df["excluded"] = ""
            if cfg.get("problem.k4.drop_exact_duplicates", True):
                df.loc[df.duplicated("sha256", keep="first"), "excluded"] = "exact duplicate"
            if cfg.get("problem.k4.exclude_bilateral", True):  # 640x161 images hold both knees, one grade
                wide = (df["width"] / df["height"]) > 2.5
                df.loc[wide & (df["excluded"] == ""), "excluded"] = "bilateral (two knees, one grade)"
        df.to_csv(mdir / f"{ds}.csv", index=False)
        out[ds] = df
    return out


def load_manifest(cfg: Config, dataset: str) -> pd.DataFrame:
    df = pd.read_csv(cfg.path("manifests") / f"{dataset}.csv", dtype={"subject_id": str, "phash": str})
    keep = df["readable"] & df["variant_selected"] & df["label_final"].notna()
    if "excluded" in df:
        keep &= df["excluded"].fillna("").eq("")
    return df[keep].assign(
        label_final=lambda d: d["label_final"].astype(int)).reset_index(drop=True)
