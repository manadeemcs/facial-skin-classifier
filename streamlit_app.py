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

EXPORT = Path(os.environ.get("SKIN_EXPORT_DIR", "exports"))
st.set_page_config(page_title="Skin Disease Classifier", page_icon="🩺", layout="wide")
st.title("🩺 Skin Disease Classifier")
st.caption("Educational prototype only — not a medical diagnosis.")

st.warning(DISCLAIMER)

@st.cache_resource
def get_predictor(model_name):
    return SkinPredictor(model_name=model_name)

models = available_models()
model_name = st.sidebar.selectbox("Select model", models)
predictor = get_predictor(model_name)

uploaded = st.file_uploader("Upload a skin image", type=["jpg", "jpeg", "png"])

if uploaded:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Uploaded image", use_container_width=True)

    if st.button("Predict"):
        with st.spinner("Analyzing image..."):
            result = predictor.predict(image)

        st.subheader("Prediction Result")
        st.success(f"Predicted class: {result['class_name']}")
        st.metric("Confidence", f"{result['confidence']:.2%}")

        st.subheader("Class probabilities")
        probs = pd.DataFrame({
            "Class": list(result["probabilities"].keys()),
            "Probability": list(result["probabilities"].values())
        })
        st.bar_chart(probs.set_index("Class"))

        st.info("This result is for educational purposes only and should not be used as a medical diagnosis.")
