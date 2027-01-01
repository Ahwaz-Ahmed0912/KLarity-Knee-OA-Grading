"""Load a model bundle and predict a single radiograph with the exact training preprocessing."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from knee_ccp.data.images import preprocess
from knee_ccp.evaluation.calibration import apply_temperature


class InputError(ValueError):
    pass


def validate_image(gray: np.ndarray) -> list[str]:
    """Return problems that make the input out of scope (empty list = acceptable)."""
    problems = []
    if gray is None or gray.ndim != 2:
        return ["could not read a single-channel image"]
    h, w = gray.shape
    if min(h, w) < 64:
        problems.append(f"image too small ({w}x{h}); expected a knee crop of at least 64 px")
    # K4 single-knee crops are 300x162 (ratio 1.85) and were evaluated padded to square, so allow up to 2.2;
    # wider images (e.g. K4's bilateral 4:1 images with two knees) are still rejected.
    if max(h, w) / max(min(h, w), 1) > 2.2:
        problems.append(f"aspect ratio {max(h, w) / max(min(h, w), 1):.1f}:1 is too wide; the model expects a cropped "
                        "single-knee radiograph (two-knee images must be cropped to one knee first)")
    if gray.std() < 8:
        problems.append("almost no contrast; this does not look like a radiograph")
    return problems


def to_gray(rgb_or_gray: np.ndarray) -> tuple[np.ndarray, list[str]]:
    warn = []
    a = np.asarray(rgb_or_gray)
    if a.ndim == 3:
        chans = a[..., :3].astype(float)
        if np.abs(chans[..., 0] - chans[..., 1]).mean() > 6 or np.abs(chans[..., 1] - chans[..., 2]).mean() > 6:
            warn.append("colour image supplied; radiographs are greyscale -- prediction is out of scope")
        a = chans.mean(-1)
    a = a.astype(np.float32)
    a = (255 * (a - a.min()) / max(a.max() - a.min(), 1e-6)).astype(np.uint8)
    return a, warn


class Predictor:
    def __init__(self, bundle_dir: str | Path):
        self.dir = Path(bundle_dir)
        self.meta = json.loads((self.dir / "bundle.json").read_text(encoding="utf-8"))
        self.kind = self.meta["kind"]
        if self.kind == "cnn":
            import torch

            from knee_ccp.neural.cnn import build_model
            ck = torch.load(self.dir / self.meta["weights"], map_location="cpu", weights_only=False)
            ncfg = ck["neural_cfg"]
            (ncfg["cnn_custom"] if ck["arch"] == "custom" else ncfg["cnn_pretrained"])["head"] = ck["head"]
            self.model = build_model(ck["arch"], ck["n_classes"], ncfg)
            self.model.load_state_dict(ck["state_dict"])
            self.model.eval()
        else:
            import joblib
            self.model = joblib.load(self.dir / self.meta["weights"])["model"]

    def predict(self, gray: np.ndarray, with_cam: bool = True) -> dict:
        img = preprocess(gray, self.meta["image_size"], self.meta.get("clahe", False))
        cam = None
        if self.kind == "cnn":
            import torch

            from knee_ccp.neural.cnn import predict_proba
            proba = predict_proba(self.model, img[None], torch.device("cpu"), batch_size=1)[0]
            if with_cam:
                from knee_ccp.explain.gradcam import GradCAM
                cam, _ = GradCAM(self.model)(img)
        else:
            from knee_ccp.features.image_features import extract
            F, _ = extract(img[None], size=self.meta["feature_size"], n_jobs=1)
            proba = self.model.predict_proba(F)[0]
        cal = apply_temperature(proba[None], self.meta["temperature"])[0]
        return {"proba": cal, "raw_proba": proba, "pred": int(cal.argmax()), "image": img, "cam": cam,
                "class_names": self.meta["class_names"]}
