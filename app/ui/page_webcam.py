"""
Webcam Detection page.
Uses Streamlit's camera_input widget (no OpenCV window required in browser).
"""

import io
import time

import numpy as np
import streamlit as st
from PIL import Image

from app.ui.styles import inject_css, confidence_badge
from app.services.predictor import TrafficSignPredictor
from app.services.history import PredictionHistory
from app.utils.image_utils import pil_to_cv2, cv2_to_pil
from app.core.config import CONFIDENCE_THRESHOLD


def render():
    inject_css()
    st.title("📡  Live Webcam Detection")
    st.markdown(
        '<p style="color:#8892a4;">Capture a frame from your webcam and run real-time traffic sign detection.</p>',
        unsafe_allow_html=True,
    )
    st.divider()

    predictor = TrafficSignPredictor()
    history   = PredictionHistory()

    # Try to load model; show friendly error if missing
    try:
        predictor.load()
    except FileNotFoundError as e:
        st.error(f"⚠️  {e}")
        st.info("Train the model first: `python training/train.py`")
        return

    # ── Controls ──────────────────────────────────────────────────────────────
    col_ctrl, col_info = st.columns([2, 1])
    with col_ctrl:
        threshold = st.slider(
            "Confidence threshold",
            min_value=0.10, max_value=0.99,
            value=CONFIDENCE_THRESHOLD,
            step=0.05,
            format="%.0f%%",
            help="Only display predictions above this confidence level",
        )
    with col_info:
        st.markdown("""
        <div class="glass-card" style="padding:0.8rem 1rem;">
          <div style="font-size:0.72rem; color:#8892a4;">
            💡 Use your browser's camera permission when prompted.<br>
            Click <b>Take Photo</b> to capture and analyse.
          </div>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    # ── Camera input ──────────────────────────────────────────────────────────
    img_file = st.camera_input("📷  Capture Traffic Sign")

    if img_file is None:
        st.markdown("""
        <div style="text-align:center; padding:2rem; color:#555;">
          <div style="font-size:3rem;">📡</div>
          <div style="margin-top:0.5rem;">Enable your webcam above to begin</div>
        </div>
        """, unsafe_allow_html=True)
        return

    pil_img = Image.open(img_file).convert("RGB")
    cv2_img = pil_to_cv2(pil_img)

    col_orig, col_ann = st.columns(2)
    with col_orig:
        st.image(pil_img, caption="Captured Frame", use_container_width=True)

    # Inference
    t0 = time.perf_counter()
    result = predictor.predict(cv2_img)
    ms = round((time.perf_counter() - t0) * 1000, 1)

    label      = result["label"]
    confidence = result["confidence"]

    annotated = predictor.draw_prediction_overlay(cv2_img, label, confidence)
    with col_ann:
        st.image(cv2_to_pil(annotated),
                 caption="AI Prediction", use_container_width=True)

    # ── Result panel ──────────────────────────────────────────────────────────
    st.divider()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("🔍 Predicted Sign",    label)
    m2.metric("📊 Confidence",         f"{confidence * 100:.1f}%")
    m3.metric("⚡ Inference Speed",    f"{ms} ms")
    m4.metric("🎯 Threshold",          f"{threshold * 100:.0f}%")

    # Badge with gating
    if confidence >= threshold:
        st.markdown(
            f'<div style="margin-top:0.5rem;">Result: {confidence_badge(confidence)} '
            f'<b style="color:#00ff88; margin-left:0.5rem;">{label}</b></div>',
            unsafe_allow_html=True,
        )
        history.add(result, source="webcam")
    else:
        st.warning(
            f"Confidence ({confidence * 100:.1f}%) is below the threshold "
            f"({threshold * 100:.0f}%). Try recapturing a clearer image."
        )

    # Download
    buf = io.BytesIO()
    cv2_to_pil(annotated).save(buf, format="PNG")
    st.download_button(
        "⬇️  Save Annotated Frame",
        data=buf.getvalue(),
        file_name="webcam_detection.png",
        mime="image/png",
    )
