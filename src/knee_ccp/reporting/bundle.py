"""Package the chosen model for the demo: weights + preprocessing + label map + calibration temperature.

The deployed model is chosen on CV evidence (see DECISIONS.md); this only packages it."""
from __future__ import annotations

import shutil

from knee_ccp.core.config import Config
from knee_ccp.core.utils import sha256_file, write_json
from knee_ccp.evaluation.calibration import fit_temperature
from knee_ccp.evaluation.predictions import load_predictions


def make_bundle(cfg: Config, model_name: str):
    p = load_predictions(cfg, model_name)
    ok = p["oof_fold"] >= 0
    T = fit_temperature(p["oof_proba"][ok], p["oof_y"][ok]) if ok.any() else 1.0
    out = cfg.path("artifacts") / "bundles" / model_name
    out.mkdir(parents=True, exist_ok=True)
    meta = {"model": model_name, "kind": p["meta"].get("kind"), "problem": cfg.code,
            "class_names": cfg.class_names, "temperature": T,
            "image_size": int(cfg.get("project.image.size", 224)), "clahe": bool(cfg.get("project.image.clahe", False)),
            "feature_size": int(cfg.get("project.image.feature_size", 128)),
            "disclaimer": "Academic prototype for CS446 CCP. Not a medical device; not for clinical use."}
    if meta["kind"] == "cnn":
        src = cfg.path("artifacts") / "checkpoints" / f"{cfg.code}_{model_name}.pt"
        shutil.copy2(src, out / "model.pt")
        meta["weights"] = "model.pt"
    elif meta["kind"] == "classical":
        src = cfg.path("artifacts") / "models" / cfg.code / f"{model_name}.joblib"
        shutil.copy2(src, out / "model.joblib")
        meta["weights"] = "model.joblib"
    else:
        raise SystemExit(f"bundling {meta['kind']} models is not supported; pick a CNN or classical model")
    meta["sha256"] = sha256_file(out / meta["weights"])
    write_json(meta, out / "bundle.json")
    print(f"[bundle] {model_name} -> {out}  (temperature {T:.3f})")
    return out
