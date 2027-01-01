"""CS446 CCP demo: KL grade from a cropped knee radiograph.

Run:  streamlit run app/streamlit_app.py -- --bundle artifacts/bundles/<model>
Uploads are processed in memory and never written to disk.
"""
from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from knee_ccp.explain.gradcam import overlay  # noqa: E402
from knee_ccp.reporting.inference import Predictor, to_gray, validate_image  # noqa: E402

LOW_CONFIDENCE = 0.40


def _bundle_arg() -> Path:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=None)
    args, _ = ap.parse_known_args()
    if args.bundle:
        return Path(args.bundle)
    found = sorted((ROOT / "artifacts" / "bundles").glob("*/bundle.json"))
    if not found:
        st.error("No model bundle found. Create one with: knee-ccp --stage bundle --model <name>")
        st.stop()
    return found[0].parent


@st.cache_resource
def load(bundle: str) -> Predictor:
    return Predictor(bundle)


st.set_page_config(page_title="Knee OA KL grading (CS446 CCP)", layout="centered")
st.title("Knee OA severity (KL grade) from a radiograph")
st.warning("Academic prototype for the CS446 Machine Learning CCP. **Not a medical device and not for "
           "clinical use.** It can be wrong, and a heat map does not prove what the model 'looked at'.")
bundle = _bundle_arg()
pred = load(str(bundle))
st.caption(f"Model: `{pred.meta['model']}` ({pred.kind}) | calibrated with temperature "
           f"{pred.meta['temperature']:.2f} | bundle sha256 {pred.meta['sha256'][:12]}")

up = st.file_uploader("Upload a cropped single-knee AP radiograph (PNG/JPG)", type=["png", "jpg", "jpeg"])
if up is not None:
    img = np.array(Image.open(io.BytesIO(up.getvalue())))
    gray, warns = to_gray(img)
    problems = validate_image(gray) + warns
    if problems:
        st.error("Out of scope -- no prediction made:\n\n- " + "\n- ".join(problems))
        st.stop()
    res = pred.predict(gray)
    p, names = res["proba"], res["class_names"]
    col1, col2 = st.columns(2)
    col1.image(res["image"], caption="Model input (preprocessed)", clamp=True)
    if res["cam"] is not None:
        col2.image(overlay(res["image"], res["cam"]), caption="Grad-CAM overlay")
    if p.max() < LOW_CONFIDENCE:
        st.info(f"Uncertain: highest probability is only {p.max():.0%}. Treat this as 'no confident grade'.")
    st.subheader(f"Predicted: {names[res['pred']]}  ({p.max():.0%})")
    st.bar_chart({"probability": {n: float(v) for n, v in zip(names, p)}})
    st.caption("Probabilities are temperature-scaled on out-of-fold training predictions. Adjacent KL grades "
               "(especially KL1 vs KL2) are frequently confused, even by expert readers.")
