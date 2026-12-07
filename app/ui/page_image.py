"""
Upload Image page – single image prediction.
"""

import datetime
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image
import plotly.graph_objects as go

from app.ui.styles import inject_css, confidence_badge
from app.services.predictor import TrafficSignPredictor
from app.services.history import PredictionHistory
from app.utils.image_utils import pil_to_cv2, cv2_to_pil
from app.core.config import CLASS_LABELS


def _bar_chart(probs: list, labels: dict) -> go.Figure:
    top_n = 8
    indices = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)[:top_n]
    names   = [labels.get(i, str(i)) for i in indices]
    values  = [round(probs[i] * 100, 2) for i in indices]
    colors  = ["#00ff88" if j == 0 else "rgba(0,170,255,0.2)" for j in range(top_n)]

    fig = go.Figure(go.Bar(
        x=values, y=names, orientation="h",
        marker=dict(color=colors, line=dict(width=0)),
        text=[f"{v:.1f}%" for v in values],
        textposition="auto",
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#ccc", size=12),
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, autorange="reversed"),
        height=260,
    )
    return fig


def render():
    inject_css()
    st.title("🖼️  Image Detection")
    st.markdown('<p style="color:#8892a4;">Upload a traffic sign image for instant AI classification.</p>',
                unsafe_allow_html=True)
    st.divider()

    predictor = TrafficSignPredictor()
    history   = PredictionHistory()

    uploaded = st.file_uploader(
        "Drop an image here",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        help="Supported: JPG, PNG, BMP, WebP",
    )

    if uploaded is None:
        st.markdown("""
        <div style="text-align:center; padding:3rem; color:#555;">
          <div style="font-size:3rem;">📸</div>
          <div style="margin-top:0.5rem;">Upload an image to begin detection</div>
        </div>
        """, unsafe_allow_html=True)
        return

    pil_img = Image.open(uploaded).convert("RGB")
    cv2_img = pil_to_cv2(pil_img)

    col_img, col_res = st.columns([1, 1], gap="large")

    with col_img:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.image(pil_img, caption="Uploaded Image", use_container_width=True)
        st.markdown(f"""
        <div style="font-size:0.75rem; color:#555; margin-top:0.3rem;">
          Resolution: {pil_img.width} × {pil_img.height} px
        </div>
        """, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col_res:
        # ── Run model ──────────────────────────────────────────────────────
        try:
            predictor.load()
        except FileNotFoundError as e:
            st.error(str(e))
            return

        with st.spinner("Running AI inference …"):
            result = predictor.predict(cv2_img)

        label      = result["label"]
        confidence = result["confidence"]
        inf_ms     = result["inference_ms"]

        # Annotated image
        annotated = predictor.draw_prediction_overlay(cv2_img, label, confidence)
        st.image(cv2_to_pil(annotated),
                 caption="Annotated Prediction", use_container_width=True)

        # ── Prediction card ────────────────────────────────────────────────
        st.markdown(f"""
        <div class="glass-card" style="margin-top:1rem;">
          <div style="font-family:'Orbitron',monospace; font-size:0.65rem;
                      color:#8892a4; letter-spacing:2px;">PREDICTION</div>
          <div style="font-size:1.4rem; font-weight:700; margin:0.4rem 0 0.6rem;
                      color:#e8eaf6;">{label}</div>
          <div>Confidence: {confidence_badge(confidence)}</div>
          <div style="color:#555; font-size:0.75rem; margin-top:0.6rem;">
            Inference: {inf_ms} ms
          </div>
        </div>
        """, unsafe_allow_html=True)

        # Save to history
        history.add(result, source="image")

    # ── Top-N bar chart ──────────────────────────────────────────────────────
    st.divider()
    st.markdown("#### 📊 Class Probability Distribution")
    fig = _bar_chart(result["all_probs"], predictor.labels)
    st.plotly_chart(fig, use_container_width=True)

    # ── Download annotated image ─────────────────────────────────────────────
    import io
    buf = io.BytesIO()
    cv2_to_pil(annotated).save(buf, format="PNG")
    st.download_button(
        "⬇️  Download Annotated Image",
        data=buf.getvalue(),
        file_name=f"prediction_{label.replace(' ','_')}.png",
        mime="image/png",
    )
