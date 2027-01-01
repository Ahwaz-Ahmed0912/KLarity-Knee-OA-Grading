"""KLarity -- local dashboard for the CS446 Knee CCP (P2: label-efficient KL grading).

Run from the project folder (with the project's .venv activated):

    python dashboard/server.py            # opens http://localhost:8000
    python dashboard/server.py --port 8080 --no-browser

The server only reads the project's saved results (artifacts/, manifests/, splits/, data/processed/) and the
trained model files. Every number the dashboard shows comes from those files. Things the dashboard itself
creates (inference log, uploaded images, settings) live in artifacts/dashboard/.
"""
from __future__ import annotations

import argparse
import base64
import csv
import datetime as dt
import io
import json
import mimetypes
import re
import sys
import threading
import time
import traceback
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STATIC = HERE / "static"
sys.path.insert(0, str(ROOT / "src"))

from knee_ccp.core.config import load_config  # noqa: E402

CFG = load_config()
ART = CFG.path("artifacts")
DASH = ART / "dashboard"
UPLOADS = DASH / "uploads"
LOG_FILE = DASH / "inference_log.jsonl"
SETTINGS_FILE = DASH / "settings.json"
for d in (DASH, UPLOADS):
    d.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = list(CFG.class_names)
K = len(CLASS_NAMES)
INFER_LOCK = threading.Lock()   # torch models + Grad-CAM hooks are not thread-safe
FILE_LOCK = threading.Lock()
_CACHE: dict = {}
_CACHE_LOCK = threading.Lock()

FAMILY_ORDER = ["M-1", "M-2", "M-3", "M-4", "M-5", "M-6", "M-7", "M-8", "M-9", "Ordinal"]


# --------------------------------------------------------------------------------------------- helpers
def cached(key, fn):
    with _CACHE_LOCK:
        if key in _CACHE:
            return _CACHE[key]
    val = fn()
    with _CACHE_LOCK:
        _CACHE[key] = val
    return val


def now_iso() -> str:
    return dt.datetime.now().replace(microsecond=0).isoformat()


def num(v):
    """CSV cell -> float/int/None/str."""
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return None if isinstance(v, float) and not np.isfinite(v) else v
    s = str(v).strip()
    if s == "" or s.lower() in ("nan", "none"):
        return None
    try:
        f = float(s)
        if not np.isfinite(f):
            return None
        return int(f) if re.fullmatch(r"-?\d+", s) else f
    except ValueError:
        return s


def read_csv(path: Path, index_col: bool = False) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    out = []
    for r in rows:
        d = {}
        for k, v in r.items():
            kk = "name" if (k is None or k == "") else k
            d[kk] = num(v) if kk != "name" else v
        out.append(d)
    return out


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def to_py(o):
    if isinstance(o, dict):
        return {str(k): to_py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_py(v) for v in o]
    if isinstance(o, np.ndarray):
        return to_py(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if np.isfinite(f) else None
    if isinstance(o, Path):
        return str(o)
    return o


def png_b64(arr: np.ndarray) -> str:
    import cv2
    a = arr
    if a.ndim == 3 and a.shape[2] == 3:
        a = cv2.cvtColor(a, cv2.COLOR_RGB2BGR)
    elif a.ndim == 3 and a.shape[2] == 4:
        a = cv2.cvtColor(a, cv2.COLOR_RGBA2BGRA)
    ok, buf = cv2.imencode(".png", a)
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


def heat_rgba(cam: np.ndarray) -> np.ndarray:
    """Grad-CAM map -> RGBA jet image whose alpha follows the activation (overlaid in the browser)."""
    import cv2
    c = np.clip(cam, 0, 1)
    rgb = cv2.applyColorMap((c * 255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1]
    alpha = (np.clip(c * 1.25, 0, 1) * 235).astype(np.uint8)
    return np.dstack([rgb, alpha])


def overlay_rgb(img: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    from knee_ccp.explain.gradcam import overlay
    return overlay(img, cam, alpha)


def decode_image(data_url: str) -> np.ndarray:
    """data URL / base64 -> numpy image (gray or RGB) using Pillow."""
    from PIL import Image
    b64 = data_url.split(",", 1)[1] if "," in data_url else data_url
    raw = base64.b64decode(b64)
    im = Image.open(io.BytesIO(raw))
    if im.mode in ("I;16", "I;16B", "I"):
        a = np.asarray(im).astype(np.float32)
        a = 255 * (a - a.min()) / max(float(a.max() - a.min()), 1e-6)
        return a.astype(np.uint8)
    return np.asarray(im.convert("RGB") if im.mode not in ("L", "RGB") else im)


def safe_name(name: str) -> str:
    base = re.sub(r"[^A-Za-z0-9._ -]+", "_", Path(name or "image").name).strip() or "image"
    return base[:80]


def parse_date(s: str | None):
    if not s:
        return None
    try:
        return dt.datetime.fromisoformat(s[:19])
    except ValueError:
        return None


# --------------------------------------------------------------------------------------------- data access
def list_prediction_models() -> list[str]:
    d = ART / "predictions" / CFG.code
    return sorted(p.stem for p in d.glob("*.npz")) if d.exists() else []


def load_pred(name: str) -> dict:
    def _load():
        from knee_ccp.evaluation.predictions import load_predictions
        return load_predictions(CFG, name)
    return cached(("pred", name), _load)


def family_of(name: str, meta: dict) -> str:
    fam = meta.get("family")
    if fam:
        return fam
    if name.startswith("ORD"):
        return "Ordinal study"
    return name.split("_")[0]


def runs() -> list[dict]:
    def _load():
        out = []
        for r in read_csv(ART / "runs.csv"):
            m = {}
            try:
                m = json.loads(r.get("metrics") or "{}") if isinstance(r.get("metrics"), str) else {}
            except Exception:
                pass
            p = {}
            try:
                p = json.loads(r.get("params") or "{}") if isinstance(r.get("params"), str) else {}
            except Exception:
                pass
            out.append({"run_id": r.get("run_id"), "timestamp": r.get("timestamp"), "stage": r.get("stage"),
                        "model": r.get("model"), "variant": r.get("variant"), "fold": r.get("fold"),
                        "seed": r.get("seed"), "params": p, "metrics": {k: to_py(v) for k, v in m.items()},
                        "train_seconds": r.get("train_seconds"), "infer_ms": r.get("infer_ms_per_sample"),
                        "size_mb": r.get("size_mb")})
        return out
    return cached("runs", _load)


def benchmark_rows() -> list[dict]:
    """benchmark_full.csv + test precision/accuracy recomputed from the saved predictions."""
    def _load():
        from sklearn.metrics import precision_recall_fscore_support
        rows = read_csv(ART / "taskD" / "benchmark_full.csv")
        by = {r["model"]: r for r in rows if r.get("model")}
        for name in list_prediction_models():
            try:
                p = load_pred(name)
            except Exception:
                continue
            r = by.setdefault(name, {"model": name})
            meta = p.get("meta", {})
            r.setdefault("family", family_of(name, meta))
            r.setdefault("kind", meta.get("kind"))
            if "test_proba" in p and "test_y" in p:
                yt, yp = p["test_y"].astype(int), p["test_proba"].argmax(1)
                pr, rc, f1, _ = precision_recall_fscore_support(yt, yp, labels=list(range(K)), average="macro",
                                                                zero_division=0)
                r["test_precision_macro"] = float(pr)
                r.setdefault("test_recall_macro", float(rc))
                r.setdefault("test_f1_macro", float(f1))
                r.setdefault("test_accuracy", float((yt == yp).mean()))
            r["arch"] = meta.get("arch")
            r["n_params"] = r.get("n_params") or meta.get("n_params")
        out = sorted(by.values(), key=lambda r: -(r.get("cv_f1_macro_mean") or -1))
        for i, r in enumerate(out):
            r["rank_cv"] = i + 1
        return to_py(out)
    return cached("benchmark", _load)


def best_model() -> dict:
    rows = [r for r in benchmark_rows() if r.get("cv_f1_macro_mean") is not None]
    return rows[0] if rows else {}


def model_detail(name: str) -> dict:
    def _load():
        from sklearn.metrics import auc, confusion_matrix, precision_recall_fscore_support, roc_curve
        p = load_pred(name)
        out = {"model": name, "meta": to_py(p.get("meta", {})), "class_names": CLASS_NAMES}
        for part, py, yy in (("test", "test_proba", "test_y"), ("oof", "oof_proba", "oof_y"),
                             ("external", "ext_proba", "ext_y")):
            if py not in p or yy not in p:
                continue
            proba, y = p[py], p[yy].astype(int)
            if part == "oof" and "oof_fold" in p:
                ok = p["oof_fold"] >= 0
                proba, y = proba[ok], y[ok]
            if len(y) == 0:
                continue
            yp = proba.argmax(1)
            cm = confusion_matrix(y, yp, labels=list(range(K)))
            pr, rc, f1, sup = precision_recall_fscore_support(y, yp, labels=list(range(K)), average=None,
                                                               zero_division=0)
            roc = []
            for c in range(K):
                yb = (y == c).astype(int)
                if yb.min() == yb.max():
                    roc.append(None)
                    continue
                fpr, tpr, _ = roc_curve(yb, proba[:, c])
                if len(fpr) > 160:
                    idx = np.unique(np.linspace(0, len(fpr) - 1, 160).astype(int))
                    fpr_s, tpr_s = fpr[idx], tpr[idx]
                else:
                    fpr_s, tpr_s = fpr, tpr
                roc.append({"fpr": fpr_s.round(4), "tpr": tpr_s.round(4), "auc": float(auc(fpr, tpr))})
            out[part] = {"n": int(len(y)), "confusion": cm, "precision": pr, "recall": rc, "f1": f1,
                         "support": sup, "roc": roc, "accuracy": float((yp == y).mean()),
                         "confidence_mean": float(proba.max(1).mean())}
        return to_py(out)
    return cached(("detail", name), _load)


def stats_bundle() -> dict:
    def _matrix(path):
        rows = read_csv(path)
        if not rows:
            return None
        names = [k for k in rows[0].keys() if k != "name"]
        return {"models": names, "rows": [r["name"] for r in rows],
                "values": [[r.get(n) for n in names] for r in rows]}
    td = ART / "taskD"
    return to_py({
        "statistics": read_json(td / "statistics.json", {}),
        "nemenyi": _matrix(td / "nemenyi_pvalues.csv"),
        "mcnemar": _matrix(td / "mcnemar_pvalues_test.csv"),
        "bootstrap": read_json(td / "test_bootstrap_ci.json", {}),
        "calibration": read_csv(td / "calibration.csv"),
        "external": read_csv(td / "external_validation_top3.csv"),
        "figures": {k: f"/files/taskD/{k}.png" for k in
                    ("critical_difference_diagram", "reliability_diagram", "roc_pr_top_models")
                    if (td / f"{k}.png").exists()},
    })


# --------------------------------------------------------------------------------------------- image caches
def cache_part(part: str):
    def _load():
        from knee_ccp.data.images import load_cache
        X, y, keys = load_cache(CFG, part)
        return X, y.astype(int), keys
    return cached(("cache", part), _load)


CACHE_PARTS = ("train", "val", "test", "external")


def cache_available(part: str) -> bool:
    size = int(CFG.get("project.image.size", 224))
    return (CFG.path("processed") / f"{CFG.code}_{part}_{size}.npz").exists()


# --------------------------------------------------------------------------------------------- models / inference
def settings() -> dict:
    s = read_json(SETTINGS_FILE, {}) or {}
    return s


def save_settings(s: dict):
    with FILE_LOCK:
        SETTINGS_FILE.write_text(json.dumps(s, indent=2), encoding="utf-8")


def bundle_dirs() -> dict:
    d = ART / "bundles"
    return {p.parent.name: p.parent for p in d.glob("*/bundle.json")} if d.exists() else {}


def active_model_name() -> str | None:
    b = bundle_dirs()
    a = settings().get("active_model")
    if a in b:
        return a
    for pref in ("M8_resnet18",):
        if pref in b:
            return pref
    return sorted(b)[0] if b else None


class LoadedModel:
    def __init__(self, name: str):
        from knee_ccp.reporting.inference import Predictor
        self.name = name
        self.p = Predictor(bundle_dirs()[name])
        self.kind = self.p.kind
        self.meta = self.p.meta
        self.gradcam = None
        if self.kind == "cnn":
            from knee_ccp.explain.gradcam import GradCAM
            self.gradcam = GradCAM(self.p.model)   # hooks registered once (not per prediction)

    def predict(self, gray: np.ndarray, with_cam: bool = True) -> dict:
        from knee_ccp.data.images import preprocess
        from knee_ccp.evaluation.calibration import apply_temperature
        img = preprocess(gray, self.meta["image_size"], self.meta.get("clahe", False))
        cam = None
        if self.kind == "cnn":
            import torch
            from knee_ccp.neural.cnn import predict_proba
            proba = predict_proba(self.p.model, img[None], torch.device("cpu"), batch_size=1)[0]
            if with_cam:
                cam, _ = self.gradcam(img)
        else:
            from knee_ccp.features.image_features import extract
            F, _ = extract(img[None], size=self.meta["feature_size"], n_jobs=1)
            proba = self.p.model.predict_proba(F)[0]
            if len(proba) != K:
                full = np.zeros(K)
                full[self.p.model.classes_] = proba
                proba = full
        cal = apply_temperature(np.asarray(proba)[None], self.meta["temperature"])[0]
        return {"proba": cal, "raw_proba": np.asarray(proba), "pred": int(cal.argmax()), "image": img, "cam": cam}

    def embed(self, img: np.ndarray) -> np.ndarray:
        import torch
        from knee_ccp.neural.cnn import embeddings
        return embeddings(self.p.model, img[None], torch.device("cpu"))[0]


def get_model(name: str | None = None) -> LoadedModel:
    name = name or active_model_name()
    if not name:
        raise RuntimeError("No model bundle found. Open Model Registry and activate a model, or run "
                           "'knee-ccp --stage bundle --model M8_resnet18'.")
    if name not in bundle_dirs():
        raise RuntimeError(f"Model '{name}' has no bundle yet. Activate it in the Model Registry first.")
    return cached(("model", name), lambda: LoadedModel(name))


def ensure_bundle(name: str):
    if name in bundle_dirs():
        return bundle_dirs()[name]
    from knee_ccp.reporting.bundle import make_bundle
    return make_bundle(CFG, name)


def log_inference(entry: dict):
    entry = {"id": uuid.uuid4().hex[:10], "ts": now_iso(), **entry}
    with FILE_LOCK:
        with open(LOG_FILE, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(to_py(entry)) + "\n")
    return entry


def read_log() -> list[dict]:
    if not LOG_FILE.exists():
        return []
    out = []
    with FILE_LOCK:
        for line in LOG_FILE.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except Exception:
                pass
    return out


def run_prediction(data_url: str, filename: str, source: str, model: str | None, with_cam: bool = True) -> dict:
    from knee_ccp.reporting.inference import to_gray, validate_image
    t0 = time.perf_counter()
    name = model or active_model_name()
    base = {"source": source, "model": name, "filename": safe_name(filename)}
    try:
        raw = decode_image(data_url)
        gray, warns = to_gray(raw)
        problems = validate_image(gray) + warns
        if problems:
            ms = 1000 * (time.perf_counter() - t0)
            log_inference({**base, "ok": False, "error": "; ".join(problems), "latency_ms": ms})
            return {"ok": False, "problems": problems, "latency_ms": ms, **base}
        m = get_model(name)
        with INFER_LOCK:
            r = m.predict(gray, with_cam=with_cam)
        ms = 1000 * (time.perf_counter() - t0)
        p = r["proba"]
        entry = log_inference({**base, "ok": True, "grade": int(r["pred"]), "confidence": float(p.max()),
                               "proba": [round(float(v), 4) for v in p], "latency_ms": ms})
        res = {"ok": True, "id": entry["id"], "ts": entry["ts"], **base, "kind": m.kind,
               "grade": int(r["pred"]), "label": CLASS_NAMES[int(r["pred"])], "proba": p, "raw_proba": r["raw_proba"],
               "confidence": float(p.max()), "latency_ms": ms, "temperature": m.meta.get("temperature"),
               "image": png_b64(r["image"]), "original_size": list(gray.shape[::-1])}
        if r["cam"] is not None:
            res["heat"] = png_b64(heat_rgba(r["cam"]))
            res["overlay"] = png_b64(overlay_rgb(r["image"], r["cam"]))
            res["cam_regions"] = cam_regions(r["cam"])
        return to_py(res)
    except Exception as e:  # noqa: BLE001
        ms = 1000 * (time.perf_counter() - t0)
        log_inference({**base, "ok": False, "error": str(e), "latency_ms": ms})
        traceback.print_exc()
        return {"ok": False, "problems": [str(e)], "latency_ms": ms, **base}


def cam_regions(cam: np.ndarray) -> dict:
    """Share of Grad-CAM energy in a 3x3 grid (rows: upper/joint/lower; cols: left/centre/right)."""
    h, w = cam.shape
    total = float(cam.sum()) + 1e-8
    rows, cols = ["upper", "middle", "lower"], ["left", "centre", "right"]
    grid = []
    for i in range(3):
        row = []
        for j in range(3):
            row.append(float(cam[i * h // 3:(i + 1) * h // 3, j * w // 3:(j + 1) * w // 3].sum() / total))
        grid.append(row)
    flat = [(grid[i][j], f"{rows[i]} {cols[j]}") for i in range(3) for j in range(3)]
    flat.sort(reverse=True)
    return {"grid": grid, "top": [n for _, n in flat[:2]]}


# --------------------------------------------------------------------------------------------- image matching
MATCH_MODEL = "M8_resnet18"


def match_index() -> dict:
    """Reference set = train+val pool embeddings saved by the ResNet18 stage (same order as load_pool)."""
    def _load():
        emb = np.load(ART / "taskC" / MATCH_MODEL / "embeddings.npz")
        pool = emb["pool"].astype(np.float32)
        test = emb["test"].astype(np.float32)
        pool_n = pool / (np.linalg.norm(pool, axis=1, keepdims=True) + 1e-8)
        test_n = test / (np.linalg.norm(test, axis=1, keepdims=True) + 1e-8)
        Xtr, ytr, ktr = cache_part("train")
        _, yva, kva = cache_part("val")
        refs = [("train", i) for i in range(len(ytr))] + [("val", i) for i in range(len(yva))]
        y = np.concatenate([ytr, yva])
        keys = np.concatenate([ktr, kva])
        if len(y) != len(pool) or not np.array_equal(y, emb["pool_y"].astype(int)):
            raise RuntimeError("Saved embeddings do not line up with the image cache; rerun the ResNet18 stage.")
        # calibrate "reliable match" on the locked test set: top-1 similarity of real test radiographs
        top1 = []
        for s in range(0, len(test_n), 256):
            top1.append((test_n[s:s + 256] @ pool_n.T).max(1))
        top1 = np.concatenate(top1)
        return {"pool": pool_n, "y": y, "keys": keys, "refs": refs,
                "thr_reliable": float(np.percentile(top1, 5)), "thr_strong": float(np.percentile(top1, 50)),
                "test_top1": top1}
    return cached("match_index", _load)


def match_model() -> LoadedModel:
    if MATCH_MODEL not in bundle_dirs():
        ensure_bundle(MATCH_MODEL)
    return get_model(MATCH_MODEL)


def ref_image(part: str, idx: int) -> np.ndarray:
    X, _, _ = cache_part(part)
    return X[int(idx)]


def run_match(data_url: str, filename: str, k: int = 12) -> dict:
    from knee_ccp.reporting.inference import to_gray, validate_image
    t0 = time.perf_counter()
    raw = decode_image(data_url)
    gray, warns = to_gray(raw)
    problems = validate_image(gray) + warns
    if problems:
        log_inference({"source": "matching", "model": MATCH_MODEL, "filename": safe_name(filename), "ok": False,
                       "error": "; ".join(problems), "latency_ms": 1000 * (time.perf_counter() - t0)})
        return {"ok": False, "problems": problems}
    idx = match_index()
    m = match_model()
    with INFER_LOCK:
        r = m.predict(gray, with_cam=True)
        e = m.embed(r["image"])
    e = e / (np.linalg.norm(e) + 1e-8)
    sims = idx["pool"] @ e
    order = np.argsort(-sims)[:max(1, min(int(k), 48))]
    matches = []
    for rank, j in enumerate(order):
        part, i = idx["refs"][j]
        matches.append({"rank": rank + 1, "part": part, "idx": int(i), "key": Path(str(idx["keys"][j])).name,
                        "grade": int(idx["y"][j]), "label": CLASS_NAMES[int(idx["y"][j])],
                        "similarity": float(sims[j]),
                        "thumb": f"/api/img/{part}/{int(i)}.png"})
    top1 = float(sims[order[0]])
    w = np.clip(np.array([m_["similarity"] for m_ in matches]), 0, None)
    votes = np.zeros(K)
    for m_, wi in zip(matches, w):
        votes[m_["grade"]] += wi
    votes = votes / votes.sum() if votes.sum() > 0 else votes
    pct = float((idx["test_top1"] <= top1).mean())
    ms = 1000 * (time.perf_counter() - t0)
    entry = log_inference({"source": "matching", "model": MATCH_MODEL, "filename": safe_name(filename), "ok": True,
                           "grade": int(r["pred"]), "confidence": float(r["proba"].max()),
                           "proba": [round(float(v), 4) for v in r["proba"]], "latency_ms": ms,
                           "top_similarity": top1})
    return to_py({
        "ok": True, "id": entry["id"], "filename": safe_name(filename), "model": MATCH_MODEL,
        "prediction": {"grade": int(r["pred"]), "label": CLASS_NAMES[int(r["pred"])], "proba": r["proba"],
                       "confidence": float(r["proba"].max())},
        "image": png_b64(r["image"]), "heat": png_b64(heat_rgba(r["cam"])),
        "overlay": png_b64(overlay_rgb(r["image"], r["cam"])), "cam_regions": cam_regions(r["cam"]),
        "matches": matches, "neighbour_grade_share": votes,
        "reliability": {"top1": top1, "threshold_reliable": idx["thr_reliable"],
                        "threshold_strong": idx["thr_strong"], "reliable": top1 >= idx["thr_reliable"],
                        "percentile_vs_test": pct,
                        "explanation": "Cosine similarity of ResNet18 image embeddings. 'Reliable' means the "
                                       "closest reference is at least as similar as for 95% of real test "
                                       "radiographs (5th percentile of their top-1 similarity)."},
        "reference_set": {"size": int(len(idx["y"])), "parts": ["train", "val"]},
        "latency_ms": ms,
    })


def match_detail(data_url: str, part: str, i: int) -> dict:
    from knee_ccp.reporting.inference import to_gray
    gray, _ = to_gray(decode_image(data_url))
    idx = match_index()
    m = match_model()
    ref = ref_image(part, i)
    _, y, keys = cache_part(part)
    with INFER_LOCK:
        q = m.predict(gray, with_cam=True)
        rr = m.predict(ref, with_cam=True)
        eq, er = m.embed(q["image"]), m.embed(rr["image"])
    sim = float(eq @ er / (np.linalg.norm(eq) * np.linalg.norm(er) + 1e-8))
    diff = np.abs(q["image"].astype(np.int16) - rr["image"].astype(np.int16)).astype(np.uint8)
    return to_py({
        "ok": True, "similarity": sim,
        "query": {"image": png_b64(q["image"]), "heat": png_b64(heat_rgba(q["cam"])), "proba": q["proba"],
                  "grade": int(q["pred"]), "regions": cam_regions(q["cam"])},
        "reference": {"image": png_b64(rr["image"]), "heat": png_b64(heat_rgba(rr["cam"])), "proba": rr["proba"],
                      "grade_pred": int(rr["pred"]), "grade_true": int(y[int(i)]),
                      "key": Path(str(keys[int(i)])).name, "part": part, "regions": cam_regions(rr["cam"])},
        "pixel_difference": png_b64(diff),
        "cam_overlap": float(np.minimum(q["cam"], rr["cam"]).sum() / (np.maximum(q["cam"], rr["cam"]).sum() + 1e-8)),
    })


# --------------------------------------------------------------------------------------------- page payloads
def datasets_payload() -> dict:
    def _load():
        man = CFG.path("manifests")
        out = []
        split = read_json(CFG.path("splits") / f"{CFG.code}.json", {}) or {}
        for ds, title, desc, url in (
            ("K3", "Knee Osteoarthritis Severity Grading (K3)",
             "Chen et al., 2019. Single-knee crops from the Osteoarthritis Initiative, graded KL 0-4. "
             "Train / validation / locked test come from this set.", "https://data.mendeley.com/datasets/56rmx5bjcr/1"),
            ("K4", "Digital Knee X-ray Images (K4)",
             "Gornale & Patravali, 2020. 1,650 radiographs graded by two medical experts. Used only as the "
             "external test set (never trained on).", "https://data.mendeley.com/datasets/t9ndx37v5h/1")):
            rows = read_csv(man / f"{ds}.csv")
            if not rows:
                continue
            by_split, by_grade, sizes = {}, [0] * K, []
            readable = problems = excluded = 0
            for r in rows:
                s = str(r.get("split") or "-")
                g = r.get("label_final")
                ex = r.get("excluded")
                if ex not in (None, ""):
                    excluded += 1
                if str(r.get("readable")).lower() in ("true", "1"):
                    readable += 1
                if r.get("parse_problem") not in (None, ""):
                    problems += 1
                if isinstance(g, int) and 0 <= g < K:
                    by_grade[g] += 1
                    by_split.setdefault(s, [0] * K)[g] += 1
                if isinstance(r.get("width"), (int, float)) and isinstance(r.get("height"), (int, float)):
                    sizes.append((r["width"], r["height"]))
            sz = np.array(sizes) if sizes else np.zeros((0, 2))
            out.append({"id": ds, "title": title, "description": desc, "url": url, "n_files": len(rows),
                        "by_grade": by_grade, "by_split": by_split, "readable": readable,
                        "parse_problems": problems, "excluded": excluded,
                        "size_median": [float(np.median(sz[:, 0])), float(np.median(sz[:, 1]))] if len(sz) else None,
                        "size_min": [float(sz[:, 0].min()), float(sz[:, 1].min())] if len(sz) else None,
                        "size_max": [float(sz[:, 0].max()), float(sz[:, 1].max())] if len(sz) else None})
        dup = {}
        for f, label in (("near_duplicates_K3_test_vs_trainval.csv", "K3 test vs train/val"),
                         ("near_duplicates_K4_vs_K3.csv", "K4 vs K3")):
            dup[label] = len(read_csv(man / f))
        splits = {k: len(split.get(k, [])) for k in ("train", "val", "test", "external")}
        return to_py({"datasets": out, "splits": splits, "grouped_by_subject": split.get("grouped_by_subject"),
                      "split_checksum": split.get("checksum"), "near_duplicates": dup,
                      "class_names": CLASS_NAMES,
                      "cache_parts": [p for p in CACHE_PARTS if cache_available(p)]})
    return cached("datasets", _load)


def samples_payload(part: str, grade: int | None, q: str, page: int, size: int) -> dict:
    if part not in CACHE_PARTS or not cache_available(part):
        return {"items": [], "total": 0}
    _, y, keys = cache_part(part)
    idx = np.arange(len(y))
    if grade is not None:
        idx = idx[y == grade]
    if q:
        ql = q.lower()
        idx = np.array([i for i in idx if ql in str(keys[i]).lower()], dtype=int)
    total = int(len(idx))
    sel = idx[page * size:(page + 1) * size]
    return {"total": total, "page": page, "size": size,
            "items": [{"part": part, "idx": int(i), "grade": int(y[i]), "label": CLASS_NAMES[int(y[i])],
                       "key": Path(str(keys[i])).name, "thumb": f"/api/img/{part}/{int(i)}.png"} for i in sel]}


def gallery_payload(n_per_grade: int = 3) -> dict:
    """Sample gallery for the Predict page: locked-test images (the models never trained on them)."""
    def _load():
        if not cache_available("test"):
            return {"items": []}
        _, y, keys = cache_part("test")
        rng = np.random.default_rng(7)
        items = []
        for g in range(K):
            ids = np.where(y == g)[0]
            for i in rng.choice(ids, size=min(n_per_grade, len(ids)), replace=False):
                items.append({"part": "test", "idx": int(i), "grade": g, "label": CLASS_NAMES[g],
                              "key": Path(str(keys[i])).name, "thumb": f"/api/img/test/{int(i)}.png"})
        return {"items": items}
    return cached("gallery", _load)


def registry_payload() -> dict:
    bench = {r["model"]: r for r in benchmark_rows()}
    rs = runs()
    best = best_model().get("model")
    bundles = bundle_dirs()
    active = active_model_name()
    out = []
    for name in list_prediction_models():
        p = load_pred(name)
        meta = p.get("meta", {})
        kind = meta.get("kind")
        weights = None
        if kind == "cnn":
            w = ART / "checkpoints" / f"{CFG.code}_{name}.pt"
            weights = w if w.exists() else None
        elif kind == "classical":
            w = ART / "models" / CFG.code / f"{name}.joblib"
            weights = w if w.exists() else None
        model_runs = [r for r in rs if r["model"] == name]
        ts = model_runs[-1]["timestamp"] if model_runs else None
        if ts is None:
            f = ART / "predictions" / CFG.code / f"{name}.npz"
            ts = dt.datetime.fromtimestamp(f.stat().st_mtime).replace(microsecond=0).isoformat()
        if name == active:
            status = "Active"
        elif name in bundles:
            status = "Ready"
        elif weights is not None:
            status = "Deployable"
        else:
            status = "Evaluation only"
        b = bench.get(name, {})
        arch = meta.get("arch") or {"classical": "scikit-learn pipeline", "neural": "MLP",
                                    "m9": "CNN embeddings + classical head"}.get(kind, kind)
        out.append({"model": name, "family": b.get("family") or family_of(name, meta), "kind": kind,
                    "architecture": arch, "version": f"v{max(1, len(model_runs))}", "status": status,
                    "best": name == best, "active": name == active, "bundle": name in bundles,
                    "deployable": weights is not None, "trained": ts,
                    "params": meta.get("params"), "head": meta.get("head"),
                    "n_params": b.get("n_params") or meta.get("n_params"), "size_mb": b.get("size_mb") or meta.get("size_mb"),
                    "train_seconds": b.get("train_seconds") or meta.get("train_seconds"),
                    "infer_ms": b.get("infer_ms_per_sample") or meta.get("infer_ms_per_sample"),
                    "cv_f1": b.get("cv_f1_macro_mean"), "cv_qwk": b.get("cv_qwk_mean"),
                    "test_accuracy": b.get("test_accuracy"), "test_f1": b.get("test_f1_macro"),
                    "test_qwk": b.get("test_qwk"), "test_auc": b.get("test_roc_auc_ovr"),
                    "runs": [{"timestamp": r["timestamp"], "stage": r["stage"], "variant": r["variant"],
                              "fold": r["fold"], "f1": r["metrics"].get("f1_macro"),
                              "qwk": r["metrics"].get("qwk")} for r in model_runs][-10:]})
    return to_py({"models": out, "active": active, "best": best,
                  "note": "Deployable = weights saved, can be packaged for inference. Evaluation only = predictions "
                          "saved for the benchmark (e.g. MLPs, CNN-embedding heads), no standalone weights."})


def training_payload() -> dict:
    def _load():
        cnns = {}
        for d in sorted((ART / "taskC").glob("M8_*")):
            if not d.is_dir():
                continue
            hist = read_json(d / "history.json", []) or []
            cnns[d.name] = {"final_history": hist, "folds": {}, "figures": {
                k: f"/files/taskC/{d.name}/{k}.png" for k in ("loss_curves", "embeddings_test_pca_tsne")
                if (d / f"{k}.png").exists()}}
        # per-fold epoch lines from the training logs (logs/cnn_*.txt, written by Tee-Object)
        pat = re.compile(r"^\s*(fold (\d+)|final) \[([^:\]]+):([^\]]+)\] ep (\d+) train ([\d.]+) val_loss ([\d.]+) "
                         r"val_f1 ([\d.]+)")
        res_pat = re.compile(r"^\[(M8_[^\]]+)\] fold (\d+): f1_macro=([\d.]+) qwk=([-\d.]+)")
        for logf in sorted((ROOT / "logs").glob("cnn_*.txt")):
            if "check" in logf.name:
                continue
            text = None
            for enc in ("utf-16", "utf-8-sig", "utf-8"):
                try:
                    text = logf.read_text(encoding=enc)
                    if "fold" in text or "final" in text:
                        break
                except Exception:
                    text = None
            if not text:
                continue
            folds, fold_scores, tag = {}, {}, None
            for line in text.splitlines():
                mm = pat.match(line)
                if mm:
                    f = "final" if mm.group(1) == "final" else f"fold {mm.group(2)}"
                    folds.setdefault(f, []).append({"stage": mm.group(4), "epoch": int(mm.group(5)),
                                                    "train_loss": float(mm.group(6)),
                                                    "val_loss": float(mm.group(7)),
                                                    "val_f1": float(mm.group(8))})
                    continue
                rr = res_pat.match(line.strip())
                if rr:
                    tag = rr.group(1)
                    fold_scores[f"fold {rr.group(2)}"] = {"f1": float(rr.group(3)), "qwk": float(rr.group(4))}
            if tag and tag in cnns:
                cnns[tag]["folds"] = folds
                cnns[tag]["fold_scores"] = fold_scores
                cnns[tag]["log"] = f"logs/{logf.name}"
        study = read_csv(ART / "taskC" / "torch_mlp_study.csv")
        grad = read_json(ART / "taskC" / "numpy_mlp_gradient_check.json", {})
        bench = {r["model"]: r for r in benchmark_rows()}
        summary = []
        for name in list(cnns) + ["M7_torch_mlp", "M7_numpy_mlp"]:
            b = bench.get(name, {})
            summary.append({"model": name, "cv_f1": b.get("cv_f1_macro_mean"), "cv_f1_sd": b.get("cv_f1_macro_sd"),
                            "cv_qwk": b.get("cv_qwk_mean"), "test_accuracy": b.get("test_accuracy"),
                            "test_f1": b.get("test_f1_macro"), "train_seconds": b.get("train_seconds")})
        figs = {k: f"/files/taskC/{k}.png" for k in ("numpy_mlp_loss", "torch_mlp_loss")
                if (ART / "taskC" / f"{k}.png").exists()}
        exp = [r for r in runs() if r["stage"] in ("cnn", "neural", "classical")]
        return to_py({"cnns": cnns, "mlp_study": study, "gradient_check": grad, "summary": summary,
                      "figures": figs, "experiments": exp})
    return cached("training", _load)


def fewlabels_payload() -> dict:
    rows = read_csv(ART / "taskP2" / "label_efficiency.csv")
    return to_py({"rows": rows, "figure": "/files/taskP2/label_efficiency_curves.png"
                  if (ART / "taskP2" / "label_efficiency_curves.png").exists() else None,
                  "fractions": read_json(CFG.path("splits") / f"{CFG.code}_label_fractions.json", {}) and
                  {k: len(v) for k, v in read_json(CFG.path("splits") / f"{CFG.code}_label_fractions.json").items()}})


def research_payload() -> dict:
    p1 = ART / "p1"
    md = (p1 / "p1_summary.md").read_text(encoding="utf-8") if (p1 / "p1_summary.md").exists() else ""
    return to_py({"handcrafted_vs_deep": read_csv(p1 / "handcrafted_vs_deep.csv"),
                  "handcrafted_vs_deep_mcnemar": read_json(p1 / "handcrafted_vs_deep_mcnemar.json", {}),
                  "ordinal_vs_nominal": read_csv(p1 / "ordinal_vs_nominal.csv"),
                  "kl1_kl2": read_csv(p1 / "kl1_kl2_confusion.csv"),
                  "binary_oa": read_csv(p1 / "binary_oa_view.csv"),
                  "summary_md": md,
                  "figures": {"kl1_kl2": "/files/p1/kl1_kl2_confusion.png" if (p1 / "kl1_kl2_confusion.png").exists()
                              else None}})


def explain_payload() -> dict:
    ex, tb = ART / "explain", ART / "taskB"
    shap_top = [{"feature": r.get("name"), "value": r.get("mean_abs_shap")}
                for r in read_csv(ex / "shap_top30_M6_xgboost.csv")]
    shap_grp = [{"group": r.get("name"), "value": r.get("mean_abs_shap")}
                for r in read_csv(ex / "shap_by_group_M6_xgboost.csv")]
    perm = read_csv(ex / "grouped_permutation_importance_M1_softmax_l1.csv")
    return to_py({
        "gradcam_grids": [{"model": p.stem.replace("gradcam_", "").replace(f"{CFG.code}_", ""),
                           "src": f"/files/explain/{p.name}"} for p in sorted(ex.glob("gradcam_*.png"))],
        "shap_top": shap_top, "shap_groups": shap_grp, "permutation": perm,
        "rf_groups": read_csv(tb / "rf_importance_by_group.csv"),
        "softmax_coefficients": read_csv(tb / "softmax_top_coefficients.csv"),
        "tree_rules": (tb / "tree_rules.txt").read_text(encoding="utf-8") if (tb / "tree_rules.txt").exists() else "",
        "figures": {k: f"/files/{k}.png" for k in ("explain/shap_top20_M6_xgboost", "taskB/decision_tree",
                                                    "taskB/decision_boundaries_pca2d", "taskB/learning_curves",
                                                    "taskB/validation_curves", "taskB/knn_curse_of_dimensionality")
                    if (ART / f"{k}.png").exists()},
        "feature_groups": {"hog": "Histogram of oriented gradients (edge / shape structure)",
                           "lbp": "Local binary patterns (bone texture)",
                           "glcm": "Grey-level co-occurrence matrix (texture statistics)",
                           "jsp": "Joint-space profile (width of the gap between femur and tibia)",
                           "shp": "Shape / Hu moments", "int": "Intensity statistics"},
    })


def explain_cam(part: str, i: int, model: str | None = None) -> dict:
    name = model or (active_model_name() if get_model_kind(active_model_name()) == "cnn" else MATCH_MODEL)
    if name not in bundle_dirs():
        ensure_bundle(name)
    m = get_model(name)
    if m.kind != "cnn":
        raise RuntimeError("Grad-CAM needs a CNN model.")
    img = ref_image(part, i)
    _, y, keys = cache_part(part)
    with INFER_LOCK:
        r = m.predict(img, with_cam=True)
    return to_py({"model": name, "image": png_b64(r["image"]), "heat": png_b64(heat_rgba(r["cam"])),
                  "overlay": png_b64(overlay_rgb(r["image"], r["cam"])), "proba": r["proba"],
                  "grade_pred": int(r["pred"]), "grade_true": int(y[int(i)]), "key": Path(str(keys[int(i)])).name,
                  "regions": cam_regions(r["cam"])})


def get_model_kind(name: str | None) -> str | None:
    if not name:
        return None
    meta = read_json(bundle_dirs().get(name, Path("_")) / "bundle.json", {}) or {}
    return meta.get("kind")


def explain_samples(grade: int | None, n: int = 6) -> dict:
    if not cache_available("test"):
        return {"items": []}
    _, y, keys = cache_part("test")
    rng = np.random.default_rng(int(time.time()) % 10000)
    ids = np.arange(len(y)) if grade is None else np.where(y == grade)[0]
    sel = rng.choice(ids, size=min(n, len(ids)), replace=False) if len(ids) else []
    return {"items": [{"part": "test", "idx": int(i), "grade": int(y[i]), "label": CLASS_NAMES[int(y[i])],
                       "key": Path(str(keys[i])).name, "thumb": f"/api/img/test/{int(i)}.png"} for i in sel]}


def monitoring_payload(frm: str | None, to: str | None) -> dict:
    log = read_log()
    f, t = parse_date(frm), parse_date(to)
    if t is not None and len(to or "") <= 10:
        t = t + dt.timedelta(days=1)
    sel = []
    for e in log:
        ts = parse_date(e.get("ts"))
        if f and ts and ts < f:
            continue
        if t and ts and ts >= t:
            continue
        sel.append(e)
    ok = [e for e in sel if e.get("ok")]
    lat = [e.get("latency_ms") for e in ok if isinstance(e.get("latency_ms"), (int, float))]
    by_day, by_model, by_source = {}, {}, {}
    for e in sel:
        d = (e.get("ts") or "")[:10]
        by_day.setdefault(d, {"ok": 0, "failed": 0})["ok" if e.get("ok") else "failed"] += 1
        by_model[e.get("model") or "-"] = by_model.get(e.get("model") or "-", 0) + 1
        by_source[e.get("source") or "-"] = by_source.get(e.get("source") or "-", 0) + 1
    grades = [0] * K
    for e in ok:
        if isinstance(e.get("grade"), int):
            grades[e["grade"]] += 1
    last24 = dt.datetime.now() - dt.timedelta(hours=24)
    return to_py({"total": len(sel), "ok": len(ok), "failed": len(sel) - len(ok),
                  "avg_latency_ms": float(np.mean(lat)) if lat else None,
                  "p95_latency_ms": float(np.percentile(lat, 95)) if lat else None,
                  "last24h": sum(1 for e in log if (parse_date(e.get("ts")) or dt.datetime.min) >= last24),
                  "by_day": by_day, "by_model": by_model, "by_source": by_source, "grades": grades,
                  "confidences": [e.get("confidence") for e in ok if e.get("confidence") is not None],
                  "latencies": lat, "recent": list(reversed(sel))[:200], "class_names": CLASS_NAMES,
                  "active_model": active_model_name(), "all_time_total": len(log)})


def overview_payload() -> dict:
    ds = datasets_payload()
    bench = benchmark_rows()
    best = best_model()
    log = read_log()
    rs = runs()
    last24 = dt.datetime.now() - dt.timedelta(hours=24)
    n_upl = len(read_json(UPLOADS / "index.json", []) or [])
    total_files = sum(d["n_files"] for d in ds["datasets"])
    used = sum(ds["splits"].values())
    top = sorted([r for r in bench if r.get("cv_f1_macro_mean") is not None],
                 key=lambda r: -r["cv_f1_macro_mean"])[:12]
    recent_runs = sorted(rs, key=lambda r: r.get("timestamp") or "", reverse=True)[:10]
    return to_py({
        "kpis": {"datasets": len(ds["datasets"]), "user_collection": n_upl, "images_total": total_files,
                 "images_used": used, "models": len(bench), "best_model": best.get("model"),
                 "best_family": best.get("family"), "best_cv_f1": best.get("cv_f1_macro_mean"),
                 "best_test_accuracy": best.get("test_accuracy"), "best_test_f1": best.get("test_f1_macro"),
                 "best_test_qwk": best.get("test_qwk"), "best_test_auc": best.get("test_roc_auc_ovr"),
                 "experiments": len(rs), "inferences_24h": sum(
                     1 for e in log if (parse_date(e.get("ts")) or dt.datetime.min) >= last24),
                 "inferences_total": len(log), "active_model": active_model_name()},
        "top_models": [{"model": r["model"], "family": r.get("family"), "cv_f1": r.get("cv_f1_macro_mean"),
                        "test_f1": r.get("test_f1_macro"), "test_accuracy": r.get("test_accuracy"),
                        "test_qwk": r.get("test_qwk")} for r in top],
        "datasets": ds, "recent_runs": recent_runs, "activity": activity_feed(30),
    })


def activity_feed(n: int = 30) -> list[dict]:
    items = []
    seen = set()
    for r in runs():
        key = (r["stage"], r["model"], (r.get("timestamp") or "")[:13])
        if key in seen:
            continue
        seen.add(key)
        f1 = r["metrics"].get("f1_macro")
        txt = {"classical": "Classical model trained", "cnn": "CNN trained", "neural": "Neural network trained",
               "semi": "Few-labels run finished", "stage": "Pipeline stage finished"}.get(r["stage"], "Run finished")
        items.append({"ts": r.get("timestamp"), "type": "experiment", "title": f"{txt}: {r['model']}",
                      "detail": (f"{r.get('variant')} | F1 {f1:.3f}" if isinstance(f1, (int, float)) else r.get("variant")),
                      "link": "training.html" if r["stage"] in ("cnn", "neural") else
                      ("fewlabels.html" if r["stage"] == "semi" else "models.html")})
    for e in read_log()[-60:]:
        items.append({"ts": e.get("ts"), "type": "inference" if e.get("ok") else "error",
                      "title": ("Prediction" if e.get("ok") else "Prediction failed") + f" ({e.get('source')})",
                      "detail": (f"{e.get('filename')} -> {CLASS_NAMES[e['grade']]} ({e.get('confidence', 0):.0%})"
                                 if e.get("ok") and isinstance(e.get("grade"), int) else
                                 f"{e.get('filename')}: {e.get('error', '')[:90]}"),
                      "link": "monitoring.html"})
    for u in (read_json(UPLOADS / "index.json", []) or [])[-20:]:
        items.append({"ts": u.get("added"), "type": "dataset", "title": "Image added to user collection",
                      "detail": u.get("name"), "link": "datasets.html"})
    items = [i for i in items if i.get("ts")]
    items.sort(key=lambda i: i["ts"], reverse=True)
    return items[:n]


def notifications_payload() -> dict:
    out = []
    best = best_model()
    if best:
        out.append({"id": "best", "level": "success", "ts": None, "link": "models.html",
                    "text": f"Best model by CV macro-F1: {best['model']} ({best.get('cv_f1_macro_mean', 0):.3f})."})
    ext = read_csv(ART / "taskD" / "external_validation_top3.csv")
    for r in ext[:1]:
        if isinstance(r.get("drop_accuracy"), (int, float)) and r["drop_accuracy"] > 0.15:
            out.append({"id": "ext-drop", "level": "warning", "ts": None, "link": "models.html#external",
                        "text": f"External (K4) accuracy drops by {r['drop_accuracy']:.2f} for {r['model']} -- "
                                "a dataset shift; see External validation."})
    rs = sorted(runs(), key=lambda r: r.get("timestamp") or "", reverse=True)
    seen = set()
    for r in rs:
        if r["stage"] in seen:
            continue
        seen.add(r["stage"])
        out.append({"id": f"run-{r['run_id']}", "level": "info", "ts": r.get("timestamp"),
                    "link": "training.html" if r["stage"] in ("cnn", "neural") else "models.html",
                    "text": f"Latest {r['stage']} run: {r['model']} ({(r.get('timestamp') or '')[:16].replace('T', ' ')})."})
    fails = [e for e in read_log() if not e.get("ok")][-3:]
    for e in fails:
        out.append({"id": f"fail-{e.get('id')}", "level": "error", "ts": e.get("ts"), "link": "monitoring.html",
                    "text": f"Inference rejected for {e.get('filename')}: {str(e.get('error', ''))[:80]}"})
    if not active_model_name():
        out.append({"id": "no-model", "level": "error", "ts": None, "link": "registry.html",
                    "text": "No model is packaged for inference. Activate one in the Model Registry."})
    return {"items": out}


def search_index() -> dict:
    items = []
    for r in benchmark_rows():
        items.append({"type": "Model", "title": r["model"], "subtitle": f"{r.get('family')} | CV F1 "
                      f"{(r.get('cv_f1_macro_mean') or 0):.3f}", "link": f"registry.html#{r['model']}"})
    for d in datasets_payload()["datasets"]:
        items.append({"type": "Dataset", "title": d["title"], "subtitle": f"{d['n_files']:,} images",
                      "link": "datasets.html"})
    seen = set()
    for r in runs():
        key = (r["stage"], r["model"], r["variant"])
        if key in seen:
            continue
        seen.add(key)
        items.append({"type": "Experiment", "title": f"{r['model']} ({r['variant']})",
                      "subtitle": f"{r['stage']} | {(r.get('timestamp') or '')[:16].replace('T', ' ')}",
                      "link": "fewlabels.html" if r["stage"] == "semi" else
                      ("training.html" if r["stage"] in ("cnn", "neural") else "models.html")})
    return {"items": items}


# --------------------------------------------------------------------------------------------- uploads
def uploads_index() -> list[dict]:
    return read_json(UPLOADS / "index.json", []) or []


def save_uploads(files: list[dict]) -> dict:
    from knee_ccp.reporting.inference import to_gray, validate_image
    idx = uploads_index()
    added, rejected = [], []
    for f in files[:200]:
        name = safe_name(f.get("name", "image.png"))
        try:
            raw = decode_image(f["data"])
            gray, warns = to_gray(raw)
            problems = validate_image(gray) + warns
            uid = uuid.uuid4().hex[:12]
            fn = f"{uid}.png"
            import cv2
            cv2.imwrite(str(UPLOADS / fn), gray)
            item = {"id": uid, "name": name, "file": fn, "width": int(gray.shape[1]), "height": int(gray.shape[0]),
                    "added": now_iso(), "quality": "ok" if not problems else "warning", "problems": problems,
                    "label": f.get("label")}
            idx.append(item)
            added.append(item)
        except Exception as e:  # noqa: BLE001
            rejected.append({"name": name, "error": str(e)})
    with FILE_LOCK:
        (UPLOADS / "index.json").write_text(json.dumps(idx, indent=1), encoding="utf-8")
    return {"added": added, "rejected": rejected}


def delete_upload(uid: str) -> bool:
    idx = uploads_index()
    keep = [i for i in idx if i["id"] != uid]
    gone = [i for i in idx if i["id"] == uid]
    for g in gone:
        try:
            (UPLOADS / g["file"]).unlink(missing_ok=True)
        except Exception:
            pass
    with FILE_LOCK:
        (UPLOADS / "index.json").write_text(json.dumps(keep, indent=1), encoding="utf-8")
    return bool(gone)


# --------------------------------------------------------------------------------------------- exports
def export_csv(name: str) -> tuple[str, bytes] | None:
    if name == "benchmark":
        p = ART / "taskD" / "benchmark_full.csv"
        return ("klarity_benchmark.csv", p.read_bytes()) if p.exists() else None
    if name == "experiments":
        p = ART / "runs.csv"
        return ("klarity_experiments.csv", p.read_bytes()) if p.exists() else None
    if name == "fewlabels":
        p = ART / "taskP2" / "label_efficiency.csv"
        return ("klarity_few_labels.csv", p.read_bytes()) if p.exists() else None
    if name in ("inferences", "registry", "stats_pvalues"):
        buf = io.StringIO()
        if name == "inferences":
            cols = ["id", "ts", "source", "model", "filename", "ok", "grade", "confidence", "latency_ms", "error"]
            w = csv.writer(buf)
            w.writerow(cols + [f"p_{c}" for c in CLASS_NAMES])
            for e in read_log():
                pr = e.get("proba") or [""] * K
                w.writerow([e.get(c, "") for c in cols] + list(pr))
        elif name == "registry":
            rows = registry_payload()["models"]
            cols = ["model", "family", "kind", "architecture", "version", "status", "trained", "cv_f1", "cv_qwk",
                    "test_accuracy", "test_f1", "test_qwk", "test_auc", "train_seconds", "infer_ms", "size_mb"]
            w = csv.writer(buf)
            w.writerow(cols)
            for r in rows:
                w.writerow([r.get(c, "") for c in cols])
        else:
            p = ART / "taskD" / "mcnemar_pvalues_test.csv"
            return ("klarity_mcnemar_pvalues.csv", p.read_bytes()) if p.exists() else None
        return (f"klarity_{name}.csv", buf.getvalue().encode("utf-8"))
    return None


# --------------------------------------------------------------------------------------------- HTTP layer
MIME = {".html": "text/html", ".js": "application/javascript", ".css": "text/css", ".svg": "image/svg+xml",
        ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".json": "application/json",
        ".csv": "text/csv", ".md": "text/markdown", ".txt": "text/plain", ".tex": "text/plain"}
# Windows' registry can map .js to text/plain; always use explicit types
for _ext, _type in MIME.items():
    mimetypes.add_type(_type, _ext)
ALLOWED_FILE_EXT = {".png", ".jpg", ".jpeg", ".csv", ".md", ".txt", ".json", ".tex", ".svg"}


class Handler(BaseHTTPRequestHandler):
    server_version = "KLarity/1.0"

    def log_message(self, fmt, *args):  # quieter console: only errors
        if args and isinstance(args[1], str) and args[1].startswith(("4", "5")):
            sys.stderr.write("[klarity] " + (fmt % args) + "\n")

    # -- responses
    def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store" if ctype.startswith("application/json") else "max-age=60")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass   # the browser navigated away before the response finished

    def json(self, obj, code: int = 200):
        self._send(code, json.dumps(to_py(obj)).encode("utf-8"), "application/json; charset=utf-8")

    def error(self, msg: str, code: int = 400):
        self.json({"ok": False, "error": msg}, code)

    def body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        if n > 80 * 1024 * 1024:
            raise ValueError("request too large (max 80 MB)")
        raw = self.rfile.read(n) if n else b"{}"
        return json.loads(raw.decode("utf-8") or "{}")

    def static(self, rel: str):
        rel = rel.lstrip("/") or "index.html"
        p = (STATIC / rel).resolve()
        if not str(p).startswith(str(STATIC.resolve())) or not p.is_file():
            p = STATIC / "404.html"
            if not p.exists():
                return self._send(404, b"not found", "text/plain")
            return self._send(404, p.read_bytes(), "text/html; charset=utf-8")
        ctype = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript",):
            ctype += "; charset=utf-8"
        self._send(200, p.read_bytes(), ctype)

    def art_file(self, rel: str):
        p = (ART / unquote(rel)).resolve()
        if (not str(p).startswith(str(ART.resolve())) or p.suffix.lower() not in ALLOWED_FILE_EXT
                or not p.is_file() or "dashboard" in p.relative_to(ART.resolve()).parts[:1]):
            return self.error("file not found", 404)
        ctype = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
        extra = {"Content-Disposition": f'attachment; filename="{p.name}"'} if p.suffix in (".csv", ".tex", ".md") \
            and "download" in (self.path or "") else None
        self._send(200, p.read_bytes(), ctype, extra)

    # -- routing
    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        u = urlparse(self.path)
        path, q = u.path, {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if path.startswith("/api/"):
                return self.api_get(path[5:], q)
            if path.startswith("/files/"):
                return self.art_file(path[7:])
            return self.static(path)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            return self.error(f"{type(e).__name__}: {e}", 500)

    def do_POST(self):
        u = urlparse(self.path)
        try:
            return self.api_post(u.path[5:] if u.path.startswith("/api/") else "", self.body())
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            return self.error(f"{type(e).__name__}: {e}", 500)

    def do_DELETE(self):
        u = urlparse(self.path)
        m = re.fullmatch(r"/api/uploads/([0-9a-f]{6,32})", u.path)
        if m:
            return self.json({"ok": delete_upload(m.group(1))})
        return self.error("unknown endpoint", 404)

    def api_get(self, ep: str, q: dict):
        if ep == "health":
            return self.json({"ok": True, "app": "KLarity", "problem": CFG.code, "time": now_iso(),
                              "active_model": active_model_name()})
        if ep == "overview":
            return self.json(overview_payload())
        if ep == "benchmark":
            return self.json({"rows": benchmark_rows(), "class_names": CLASS_NAMES, "best": best_model().get("model")})
        m = re.fullmatch(r"model/([A-Za-z0-9_\-]+)", ep)
        if m:
            if m.group(1) not in list_prediction_models():
                return self.error("unknown model", 404)
            return self.json(model_detail(m.group(1)))
        if ep == "stats":
            return self.json(stats_bundle())
        if ep == "fewlabels":
            return self.json(fewlabels_payload())
        if ep == "training":
            return self.json(training_payload())
        if ep == "research":
            return self.json(research_payload())
        if ep == "datasets":
            return self.json(datasets_payload())
        if ep == "samples":
            g = q.get("grade")
            return self.json(samples_payload(q.get("part", "test"), int(g) if g not in (None, "", "all") else None,
                                             q.get("q", ""), int(q.get("page", 0)), min(int(q.get("size", 48)), 200)))
        if ep == "gallery":
            return self.json(gallery_payload())
        if ep == "registry":
            return self.json(registry_payload())
        if ep == "explain":
            return self.json(explain_payload())
        if ep == "explain/samples":
            g = q.get("grade")
            return self.json(explain_samples(int(g) if g not in (None, "", "all") else None, int(q.get("n", 6))))
        if ep == "explain/cam":
            return self.json(explain_cam(q.get("part", "test"), int(q.get("idx", 0)), q.get("model") or None))
        if ep == "monitoring":
            return self.json(monitoring_payload(q.get("from"), q.get("to")))
        if ep == "notifications":
            return self.json(notifications_payload())
        if ep == "search":
            return self.json(search_index())
        if ep == "runs":
            return self.json({"runs": runs()})
        if ep == "uploads":
            return self.json({"items": uploads_index()})
        m = re.fullmatch(r"uploads/([0-9a-f]{6,32})/image", ep)
        if m:
            item = next((i for i in uploads_index() if i["id"] == m.group(1)), None)
            if not item or not (UPLOADS / item["file"]).exists():
                return self.error("not found", 404)
            return self._send(200, (UPLOADS / item["file"]).read_bytes(), "image/png")
        m = re.fullmatch(r"img/(train|val|test|external)/(\d+)\.png", ep)
        if m:
            import cv2
            X, _, _ = cache_part(m.group(1))
            i = int(m.group(2))
            if i >= len(X):
                return self.error("out of range", 404)
            ok, buf = cv2.imencode(".png", X[i])
            return self._send(200, buf.tobytes(), "image/png")
        m = re.fullmatch(r"export/([a-z_]+)\.csv", ep)
        if m:
            r = export_csv(m.group(1))
            if not r:
                return self.error("nothing to export", 404)
            return self._send(200, r[1], "text/csv; charset=utf-8",
                              {"Content-Disposition": f'attachment; filename="{r[0]}"'})
        return self.error("unknown endpoint", 404)

    def api_post(self, ep: str, b: dict):
        if ep == "predict":
            if not b.get("image"):
                return self.error("no image supplied")
            return self.json(run_prediction(b["image"], b.get("filename", "upload"), b.get("source", "single"),
                                            b.get("model") or None, bool(b.get("cam", True))))
        if ep == "predict/ref":   # predict a cached reference image (sample gallery / dataset browser)
            import cv2
            img = ref_image(b["part"], int(b["idx"]))
            ok, buf = cv2.imencode(".png", img)
            url = "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()
            _, y, keys = cache_part(b["part"])
            res = run_prediction(url, Path(str(keys[int(b["idx"])])).name, b.get("source", "gallery"),
                                 b.get("model") or None, bool(b.get("cam", True)))
            res["true_grade"] = int(y[int(b["idx"])])
            return self.json(res)
        if ep == "predict/upload":
            item = next((i for i in uploads_index() if i["id"] == b.get("id")), None)
            if not item:
                return self.error("upload not found", 404)
            url = "data:image/png;base64," + base64.b64encode((UPLOADS / item["file"]).read_bytes()).decode()
            return self.json(run_prediction(url, item["name"], "collection", b.get("model") or None,
                                            bool(b.get("cam", True))))
        if ep == "match":
            if not b.get("image"):
                return self.error("no image supplied")
            return self.json(run_match(b["image"], b.get("filename", "upload"), int(b.get("k", 12))))
        if ep == "match/detail":
            return self.json(match_detail(b["image"], b["part"], int(b["idx"])))
        if ep == "registry/activate":
            name = b.get("model")
            if name not in list_prediction_models():
                return self.error("unknown model", 404)
            ensure_bundle(name)
            s = settings()
            s["active_model"] = name
            save_settings(s)
            return self.json({"ok": True, "active": name})
        if ep == "uploads":
            return self.json(save_uploads(b.get("files", [])))
        return self.error("unknown endpoint", 404)


def main():
    ap = argparse.ArgumentParser(description="KLarity dashboard server")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    try:
        srv = ThreadingHTTPServer((a.host, a.port), Handler)
    except OSError:
        print(f"\n  Port {a.port} is already in use (is KLarity already running?).")
        print(f"  Open http://localhost:{a.port} or start on another port:  python dashboard/server.py --port {a.port + 1}\n")
        return
    url = f"http://localhost:{a.port}"
    print("\n  KLarity -- knee OA KL-grading research dashboard")
    print(f"  Project : {ROOT}")
    print(f"  Model   : {active_model_name() or 'none packaged yet (see Model Registry)'}")
    print(f"  Open    : {url}   (Ctrl+C to stop)\n")

    def warm():   # load the heavy bits in the background so the first page view is quick
        try:
            benchmark_rows()
            datasets_payload()
            if active_model_name():
                get_model()
        except Exception:  # noqa: BLE001
            traceback.print_exc()
    threading.Thread(target=warm, daemon=True).start()
    if not a.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n  KLarity stopped.")
        srv.server_close()


if __name__ == "__main__":
    main()
