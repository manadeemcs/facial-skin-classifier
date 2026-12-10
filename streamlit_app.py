"""Streamlit demo. EDUCATIONAL project - not a medical device.
Run:  SKIN_EXPORT_DIR=/path/to/export streamlit run app/streamlit_app.py"""
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from skinproj import DISCLAIMER                                   # noqa: E402
from skinproj.inference import SkinPredictor, available_models   # noqa: E402

from huggingface_hub import snapshot_download

MODEL_REPO = "manadeem/facial-skin-classifier-models"

MODEL_DIR = snapshot_download(
    repo_id=MODEL_REPO,
    repo_type="model"
)

EXPORT = Path(MODEL_DIR) / "export"

st.set_page_config(page_title="Facial skin condition classifier (educational)", layout="wide")
st.title("Facial skin condition classifier")
st.error("**Educational deep-learning / computer-vision project.** " + DISCLAIMER)


@st.cache_resource(show_spinner="Loading model ...")
def load_predictor(name: str) -> SkinPredictor:
    return SkinPredictor(EXPORT / name)


models = available_models(EXPORT)
if not models:
    st.warning(f"No exported models found in `{EXPORT}`. Train the models with the notebook (it writes the "
               "`export/` folder), then set the environment variable `SKIN_EXPORT_DIR` to that folder.")
    st.stop()

default = (EXPORT / "default_model.txt").read_text().strip() if (EXPORT / "default_model.txt").exists() else models[0]
with st.sidebar:
    st.header("Settings")
    name = st.selectbox("Model", models, index=models.index(default) if default in models else 0)
    predictor = load_predictor(name)
    thr = st.slider("Confidence threshold", 0.0, 1.0, float(predictor.threshold), 0.01,
                    help="Predictions whose top probability is below this value are flagged as uncertain.")
    show_cam = st.checkbox("Show Grad-CAM", value=True)
    st.caption(f"Temperature (fitted on validation data): {predictor.temperature:.3f}")
    st.caption("Probabilities are calibrated on validation data, but a high probability is NOT a guarantee that the "
               "prediction is correct.")

tab_up, tab_cam = st.tabs(["Upload photo", "Use camera"])
with tab_up:
    up = st.file_uploader("Face photo or close-up skin photo", type=["jpg", "jpeg", "png", "bmp", "webp"])
with tab_cam:
    cam = st.camera_input("Take a photo")
src = up or cam

if src is not None:
    try:
        img = Image.open(src)
        img.load()
    except Exception as e:
        st.error(f"Could not read the image: {e}")
        st.stop()
    res = predictor.predict(img, threshold=thr)
    v = res["validation"]
    c1, c2 = st.columns([1, 1])
    with c1:
        st.image(img, caption=f"Input ({v['image_type'].replace('_', ' ')})", use_container_width=True)
        for e in v["errors"]:
            st.error(e)
        for w in v["warnings"]:
            st.info(w)
    with c2:
        if res["uncertain"]:
            st.warning("**Uncertain prediction** - " + "; ".join(res["uncertainty_reasons"] or ["see warnings"]) +
                       ". Do not rely on this result.")
        st.subheader(f"Top prediction: {res['predicted_class'].replace('_', ' ')}  ({res['confidence']:.1%})")
        df = pd.DataFrame({"class": [c.replace("_", " ") for c in res["probabilities"]],
                           "probability": list(res["probabilities"].values())}).set_index("class")
        st.bar_chart(df)
        st.caption("All six class probabilities are shown. Clear Skin means: no clearly visible instance of the "
                   "five target conditions.")
        if show_cam and v["usable"]:
            overlay, _, cls = predictor.gradcam(img)
            st.image(overlay, caption=f"Grad-CAM for '{predictor.class_names[cls]}' (regions that influenced the model; "
                                      "not a lesion segmentation)", use_container_width=True)
    st.info(res["note"])
else:
    st.write("Upload a clear, well-lit, full-face photograph or a close-up of the skin area.")
