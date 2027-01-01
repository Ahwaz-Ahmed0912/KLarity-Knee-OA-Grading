"""One prediction file per model, same format for classical and neural models.

artifacts/predictions/<P>/<model>.npz
  oof_*  out-of-fold predictions on the train+val pool (outer folds)  -> CV metrics, Friedman, 5x2 inputs
  test_* locked K3 test set                                           -> CIs, McNemar
  ext_*  K4 external set                                              -> external validation
"""
from __future__ import annotations

import json

import numpy as np

from knee_ccp.core.config import Config


def pred_dir(cfg: Config):
    d = cfg.path("artifacts") / "predictions" / cfg.code
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_predictions(cfg: Config, model: str, meta: dict | None = None, **arrays) -> None:
    np.savez_compressed(pred_dir(cfg) / f"{model}.npz", meta=np.array(json.dumps(meta or {})), **arrays)


def load_predictions(cfg: Config, model: str) -> dict:
    d = np.load(pred_dir(cfg) / f"{model}.npz", allow_pickle=False)
    out = {k: d[k] for k in d.files}
    out["meta"] = json.loads(str(out["meta"]))
    return out


def list_models(cfg: Config) -> list[str]:
    return sorted(p.stem for p in pred_dir(cfg).glob("*.npz"))
