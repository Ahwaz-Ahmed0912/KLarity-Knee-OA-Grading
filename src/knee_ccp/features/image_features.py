"""Handcrafted radiograph features for the classical models (Task A.2).

Groups (each column name is prefixed with its group so SHAP / importances read clinically):
  hog_*   Histogram of Oriented Gradients (Dalal & Triggs) -- bone edges, osteophyte outlines
  lbp_*   uniform Local Binary Pattern histograms, 2 radii, whole image + joint band (Ojala et al.)
  glcm_*  Haralick GLCM properties over 3 distances x 4 angles (Haralick et al.)
  int_*   intensity histogram + moments
  jsp_*   joint-space intensity profile: row means through the central band (JSN proxy), medial/lateral halves
  shp_*   shape/edge descriptors: edge density by region, bone-mask area, Hu moments
"""
from __future__ import annotations

import cv2
import numpy as np
from joblib import Parallel, delayed
from scipy.stats import kurtosis, skew
from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern

GLCM_PROPS = ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM")
GLCM_DIST = (1, 2, 4)
GLCM_ANG = (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)
LBP_CFG = ((8, 1), (16, 2))


def _lbp_hist(img: np.ndarray, p: int, r: int) -> np.ndarray:
    codes = local_binary_pattern(img, p, r, method="uniform")
    h, _ = np.histogram(codes, bins=np.arange(p + 3), density=True)
    return h


def _joint_band(img: np.ndarray) -> np.ndarray:
    s = img.shape[0]
    return img[int(0.3 * s):int(0.7 * s), :]


def _profile(img: np.ndarray, n: int = 32) -> np.ndarray:
    prof = img.mean(axis=1)
    return np.interp(np.linspace(0, len(prof) - 1, n), np.arange(len(prof)), prof)


def features_one(img: np.ndarray) -> np.ndarray:
    img = img.astype(np.uint8)
    s = img.shape[0]
    f = []
    # HOG
    f.append(hog(img, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), feature_vector=True))
    # LBP whole + joint band
    band = _joint_band(img)
    for p, r in LBP_CFG:
        f.append(_lbp_hist(img, p, r))
        f.append(_lbp_hist(band, p, r))
    # GLCM on 64 grey levels
    q = (img // 4).astype(np.uint8)
    glcm = graycomatrix(q, distances=GLCM_DIST, angles=GLCM_ANG, levels=64, symmetric=True, normed=True)
    f.append(np.concatenate([graycoprops(glcm, prop).ravel() for prop in GLCM_PROPS]))
    # Intensity
    hist, _ = np.histogram(img, bins=32, range=(0, 256), density=True)
    flat = img.astype(np.float64).ravel()
    f.append(np.concatenate([hist, [flat.mean(), flat.std(), skew(flat), kurtosis(flat)]]))
    # Joint-space profile: central columns, then medial / lateral halves
    centre = img[:, int(0.25 * s):int(0.75 * s)]
    prof = _profile(centre)
    mid = prof[8:24]
    jsp = [prof, [mid.min(), float(np.argmin(mid)), prof.max() - mid.min()]]
    for half in (img[:, : s // 2], img[:, s // 2:]):
        hp = _profile(half)[8:24]
        jsp.append([hp.min(), float(np.argmin(hp))])
    f.append(np.concatenate([np.ravel(x) for x in jsp]))
    # Shape / edges
    edges = cv2.Canny(img, 50, 150) > 0
    thirds = [edges[i * s // 3:(i + 1) * s // 3].mean() for i in range(3)]
    _, mask = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    hu = cv2.HuMoments(cv2.moments(mask, binaryImage=True)).ravel()
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)
    f.append(np.concatenate([[edges.mean(), *thirds, (mask > 0).mean()], hu]))
    return np.concatenate(f).astype(np.float32)


def feature_names(size: int) -> list[str]:
    img = np.zeros((size, size), dtype=np.uint8)
    n_hog = hog(img, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), feature_vector=True).size
    names = [f"hog_{i}" for i in range(n_hog)]
    for p, r in LBP_CFG:
        names += [f"lbp_p{p}r{r}_whole_{b}" for b in range(p + 2)]
        names += [f"lbp_p{p}r{r}_joint_{b}" for b in range(p + 2)]
    names += [f"glcm_{prop}_d{d}_a{int(np.degrees(a))}" for prop in GLCM_PROPS for d in GLCM_DIST for a in GLCM_ANG]
    names += [f"int_hist_{b}" for b in range(32)] + ["int_mean", "int_std", "int_skew", "int_kurt"]
    names += [f"jsp_profile_{i}" for i in range(32)] + ["jsp_min", "jsp_argmin", "jsp_depth",
                                                         "jsp_halfA_min", "jsp_halfA_argmin",
                                                         "jsp_halfB_min", "jsp_halfB_argmin"]
    names += ["shp_edge_density", "shp_edge_top", "shp_edge_mid", "shp_edge_bottom", "shp_bone_area"]
    names += [f"shp_hu_{i}" for i in range(7)]
    return names


def extract(X: np.ndarray, size: int = 128, n_jobs: int = -1) -> tuple[np.ndarray, list[str]]:
    """X: (N, H, W) uint8 -> (N, D) float32 handcrafted features at size x size."""
    small = [cv2.resize(x, (size, size), interpolation=cv2.INTER_AREA) for x in X]
    rows = Parallel(n_jobs=n_jobs, batch_size=32)(delayed(features_one)(im) for im in small)
    F = np.vstack(rows)
    names = feature_names(size)
    assert F.shape[1] == len(names), (F.shape, len(names))
    return F, names


def feature_groups(names: list[str]) -> dict[str, np.ndarray]:
    groups: dict[str, list[int]] = {}
    for i, n in enumerate(names):
        groups.setdefault(n.split("_")[0], []).append(i)
    return {k: np.array(v) for k, v in groups.items()}
