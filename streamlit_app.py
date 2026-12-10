"""Premium dermatology AI dashboard.
Educational project — not a medical device.
"""

import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from skinproj import DISCLAIMER
from skinproj.inference import SkinPredictor, available_models

EXPORT = Path(
    os.environ.get(
        "SKIN_EXPORT_DIR",
        Path(__file__).resolve().parent.parent / "export"
    )
)

st.set_page_config(
    page_title="DermaScan | AI Skin Analysis",
    page_icon="✚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- CUSTOM MEDICAL THEME ----------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #F4F8FB;
    color: #18344B;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

[data-testid="stSidebar"] {
    background: #EAF2F7;
    border-right: 1px solid #DCE8EF;
}

[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #183B55;
}

h1, h2, h3 {
    color: #183B55 !important;
    font-weight: 700 !important;
}

p, label {
    color: #63798B;
}

.hero {
    background: linear-gradient(120deg, #153B56, #176C78);
    padding: 35px;
    border-radius: 20px;
    color: white;
    margin-bottom: 25px;
    box-shadow: 0 8px 25px rgba(21,59,86,0.12);
}

.hero h1 {
    color: white !important;
    font-size: 34px;
    margin-bottom: 8px;
}

.hero p {
    color: #D8EDF0;
    font-size: 15px;
    margin-bottom: 0;
}

.eyebrow {
    color: #A7E5DC;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.section-label {
    color: #198A89;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1.5px;
    text-transform: uppercase;
}

.med-card {
    background: white;
    padding: 23px;
    border: 1px solid #E1EAF0;
    border-radius: 16px;
    margin-bottom: 16px;
    box-shadow: 0 4px 15px rgba(31,68,91,0.035);
}

.metric-label {
    color: #8295A4;
    font-size: 12px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 1px;
}

.metric-value {
    color: #176C78;
    font-size: 30px;
    font-weight: 800;
    margin-top: 7px;
}

.result-card {
    background: #EAF6F4;
    border: 1px solid #C9E8E2;
    border-radius: 16px;
    padding: 24px;
    margin: 12px 0 20px;
}

.result-card h2 {
    color: #176C78 !important;
    margin-bottom: 8px;
}

.info-card {
    background: #EAF2F8;
    border-left: 4px solid #3989A5;
    padding: 17px;
    border-radius: 8px;
    margin: 12px 0;
    color: #31536B;
}

div.stButton > button {
    background: #176C78;
    color: white;
    border: none;
    border-radius: 10px;
    padding: 10px 20px;
    font-weight: 600;
}

div.stButton > button:hover {
    background: #125765;
    color: white;
}

[data-testid="stFileUploader"] {
    background: white;
    border: 1px dashed #91B7C5;
    border-radius: 14px;
    padding: 16px;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 15px;
    border-bottom: 1px solid #DCE8EF;
}

.stTabs [data-baseweb="tab"] {
    color: #63798B;
    font-weight: 600;
}

.stTabs [aria-selected="true"] {
    color: #176C78 !important;
}

hr {
    border-color: #DFE9EF;
}

.footer {
    text-align: center;
    padding: 25px;
    color: #8295A4;
    font-size: 12px;
}
</style>
""", unsafe_allow_html=True)


# ---------------- HEADER ----------------

st.markdown("""
<div class="hero">
    <div class="eyebrow">✚ DERMATOLOGY INTELLIGENCE PLATFORM</div>
    <h1>DermaScan AI</h1>
    <p>
        Intelligent facial skin image analysis powered by
        deep learning and computer vision.
    </p>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="info-card">
    <b>Clinical research disclaimer</b><br>
    This platform is an educational AI research project.
    It is not a medical device, does not provide a diagnosis,
    and must not replace professional dermatological advice.
</div>
""", unsafe_allow_html=True)


# ---------------- MODEL LOADING ----------------

@st.cache_resource(show_spinner="Initializing AI model...")
def load_predictor(name):
    return SkinPredictor(EXPORT / name)


models = available_models(EXPORT)

if not models:
    st.warning(
        f"No exported models found in `{EXPORT}`. "
        "Train the models and make sure the export folder is available."
    )
    st.stop()

default = (
    (EXPORT / "default_model.txt").read_text().strip()
    if (EXPORT / "default_model.txt").exists()
    else models[0]
)

# ---------------- SIDEBAR ----------------

with st.sidebar:
    st.markdown("## ✚ DermaScan")
    st.caption("AI Diagnostic Research Suite")

    st.divider()

    st.markdown("### Model configuration")

    name = st.selectbox(
        "Select AI model",
        models,
        index=models.index(default) if default in models else 0
    )

    predictor = load_predictor(name)

    st.markdown("### Analysis settings")

    thr = st.slider(
        "Confidence threshold",
        0.0, 1.0,
        float(predictor.threshold),
        0.01
    )

    show_cam = st.toggle("Enable Grad-CAM analysis", value=True)

    st.divider()

    st.markdown("### Model information")

    st.caption(f"Temperature: {predictor.temperature:.3f}")

    st.caption(
        "Probabilities are calibrated on validation data. "
        "Confidence does not guarantee correctness."
    )

    st.divider()

    st.caption("DERMASCAN AI • EDUCATIONAL EDITION")


# ---------------- MAIN WORKSPACE ----------------

st.markdown('<div class="section-label">IMAGE ANALYSIS WORKSPACE</div>',
            unsafe_allow_html=True)

st.markdown("## Start your skin analysis")

st.write(
    "Upload a facial photograph or capture an image to explore "
    "the AI model's predictions."
)

tab_up, tab_cam = st.tabs([
    "📁  Upload image",
    "📷  Camera capture"
])

with tab_up:
    up = st.file_uploader(
        "Choose a facial or skin image",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        help="Use a clear, well-lit photograph."
    )

with tab_cam:
    cam = st.camera_input("Capture skin image")

src = up or cam


# ---------------- IMAGE ANALYSIS ----------------

if src is not None:

    try:
        img = Image.open(src).convert("RGB")
        img.load()

    except Exception as e:
        st.error(f"Unable to read image: {e}")
        st.stop()

    st.divider()

    with st.spinner("Analyzing image with the AI model..."):
        res = predictor.predict(img, threshold=thr)

    v = res["validation"]

    st.markdown(
        '<div class="section-label">ANALYSIS RESULTS</div>',
        unsafe_allow_html=True
    )

    st.markdown("## Skin image assessment")

    image_col, result_col = st.columns([1, 1.15], gap="large")

    with image_col:
        st.markdown("### Uploaded image")

        st.image(
            img,
            use_container_width=True
        )

        st.caption(
            f"Image type: {v['image_type'].replace('_', ' ').title()}"
        )

        for error in v["errors"]:
            st.error(error)

        for warning in v["warnings"]:
            st.warning(warning)

    with result_col:

        if res["uncertain"]:
            st.warning(
                "**Uncertain prediction:** "
                + "; ".join(
                    res["uncertainty_reasons"] or ["See validation warnings"]
                )
                + ". Do not rely on this result."
            )

        predicted = res["predicted_class"].replace("_", " ").title()

        st.markdown(f"""
        <div class="result-card">
            <div class="metric-label">TOP MODEL PREDICTION</div>
            <h2>{predicted}</h2>
            <div class="metric-label">MODEL CONFIDENCE</div>
            <div class="metric-value">{res['confidence']:.1%}</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("### Prediction confidence")

        df = pd.DataFrame({
            "Class": [
                c.replace("_", " ").title()
                for c in res["probabilities"]
            ],
            "Probability": list(res["probabilities"].values())
        }).set_index("Class")

        st.bar_chart(
            df,
            horizontal=True,
            color="#238B89"
        )

        st.caption(
            "All six class probabilities are displayed. "
            "Clear Skin means no clearly visible instance "
            "of the five target conditions."
        )

    # ---------------- GRAD-CAM ----------------

    if show_cam and v["usable"]:

        st.divider()

        st.markdown(
            '<div class="section-label">MODEL INTERPRETABILITY</div>',
            unsafe_allow_html=True
        )

        st.markdown("## Visual AI attention analysis")

        st.write(
            "Grad-CAM highlights image regions that influenced "
            "the model's prediction. It is not a lesion segmentation "
            "or clinical diagnostic map."
        )

        overlay, _, cls = predictor.gradcam(img)

        cam_col1, cam_col2 = st.columns([1, 1])

        with cam_col1:
            st.image(
                img,
                caption="Original image",
                use_container_width=True
            )

        with cam_col2:
            st.image(
                overlay,
                caption=f"Grad-CAM: {predictor.class_names[cls]}",
                use_container_width=True
            )

    st.divider()

    st.markdown("""
    <div class="info-card">
        <b>Important medical notice</b><br>
        AI predictions are experimental and may be incorrect.
        They should not be used to diagnose, treat, or rule out
        any skin condition. Consult a qualified dermatologist
        for medical evaluation.
    </div>
    """, unsafe_allow_html=True)

    st.info(res["note"])

else:

    st.markdown("""
    <div class="med-card">
        <h3>✚ Ready for image analysis</h3>
        <p>
            Upload an image using the panel above to begin.
            For more meaningful model evaluation, use a clear,
            well-lit image with the relevant skin area visible.
        </p>
    </div>
    """, unsafe_allow_html=True)


# ---------------- FOOTER ----------------

st.markdown("""
<div class="footer">
    <b>DERMASCAN AI</b><br>
    AI-powered dermatology research interface<br><br>
    Educational project • Not intended for clinical diagnosis
</div>
""", unsafe_allow_html=True)
