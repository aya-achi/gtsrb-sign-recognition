"""
Video Detection page – process uploaded video file frame-by-frame.
"""

import io
import time
import tempfile
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from app.ui.styles import inject_css, confidence_badge
from app.services.predictor import TrafficSignPredictor
from app.services.history import PredictionHistory
from app.utils.image_utils import pil_to_cv2, cv2_to_pil, draw_fps
from app.core.config import CONFIDENCE_THRESHOLD


def render():
    inject_css()
    st.title("📹  Video Detection")
    st.markdown(
        '<p style="color:#8892a4;">Upload a video file to detect traffic signs frame by frame.</p>',
        unsafe_allow_html=True,
    )
    st.divider()

    predictor = TrafficSignPredictor()
    history   = PredictionHistory()

    try:
        predictor.load()
    except FileNotFoundError as e:
        st.error(str(e))
        return

    # ── Upload ────────────────────────────────────────────────────────────────
    uploaded = st.file_uploader(
        "Upload video",
        type=["mp4", "avi", "mov", "mkv"],
        help="Supported: MP4, AVI, MOV, MKV",
    )

    if uploaded is None:
        st.markdown("""
        <div style="text-align:center; padding:3rem; color:#555;">
          <div style="font-size:3rem;">🎥</div>
          <div>Upload a video file to begin detection</div>
        </div>
        """, unsafe_allow_html=True)
        return

    # ── Options ───────────────────────────────────────────────────────────────
    col_opt1, col_opt2, col_opt3 = st.columns(3)
    with col_opt1:
        skip = st.slider("Process every N-th frame", 1, 10, 3,
                         help="Higher = faster but may miss signs")
    with col_opt2:
        max_frames = st.slider("Max frames to process", 50, 2000, 300)
    with col_opt3:
        threshold = st.slider("Confidence threshold", 0.10, 0.99,
                              CONFIDENCE_THRESHOLD, step=0.05)

    if not st.button("▶️  Start Detection"):
        return

    # ── Processing ────────────────────────────────────────────────────────────
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp.write(uploaded.read())
        tmp_path = tmp.name

    cap = cv2.VideoCapture(tmp_path)
    if not cap.isOpened():
        st.error("Cannot open video file.")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps_src      = cap.get(cv2.CAP_PROP_FPS) or 25

    # UI placeholders
    progress_bar = st.progress(0, text="Processing …")
    frame_placeholder = st.empty()
    metric_cols = st.columns(4)
    met_frame   = metric_cols[0].empty()
    met_det     = metric_cols[1].empty()
    met_conf    = metric_cols[2].empty()
    met_fps     = metric_cols[3].empty()

    detections      = []
    frame_idx       = 0
    detection_count = 0
    t_start         = time.perf_counter()
    last_result     = {"label": "–", "confidence": 0.0}

    while cap.isOpened() and frame_idx < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % skip == 0:
            result = predictor.predict(frame)
            if result["confidence"] >= threshold:
                last_result = result
                detection_count += 1
                detections.append({
                    "frame": frame_idx,
                    "label": result["label"],
                    "confidence": round(result["confidence"] * 100, 1),
                })
                history.add(result, source="video")

        # Annotate displayed frame
        elapsed = time.perf_counter() - t_start
        proc_fps = (frame_idx + 1) / elapsed if elapsed > 0 else 0
        annotated = predictor.draw_prediction_overlay(
            frame, last_result["label"], last_result["confidence"])
        draw_fps(annotated, proc_fps)

        # Update UI every 5 frames
        if frame_idx % 5 == 0:
            rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(rgb, channels="RGB",
                                    use_container_width=True)
            pct = min(frame_idx / max(total_frames, max_frames), 1.0)
            progress_bar.progress(pct, text=f"Frame {frame_idx}/{min(total_frames, max_frames)}")
            met_frame.metric("Frame", frame_idx)
            met_det.metric("Detections", detection_count)
            met_conf.metric("Last Conf.", f"{last_result['confidence']*100:.1f}%")
            met_fps.metric("Proc. FPS", f"{proc_fps:.1f}")

        frame_idx += 1

    cap.release()
    progress_bar.progress(1.0, text="✓ Processing complete")

    # ── Summary ───────────────────────────────────────────────────────────────
    st.divider()
    st.markdown("### 📋 Detection Summary")
    total_time = time.perf_counter() - t_start
    col_s1, col_s2, col_s3 = st.columns(3)
    col_s1.metric("Frames Processed", frame_idx)
    col_s2.metric("Signs Detected",   detection_count)
    col_s3.metric("Processing Time",  f"{total_time:.1f} s")

    if detections:
        import pandas as pd
        df = pd.DataFrame(detections)
        st.markdown("#### Detection Log")
        st.dataframe(
            df.style.background_gradient(subset=["confidence"], cmap="Greens"),
            use_container_width=True,
        )

        # Export CSV
        csv = df.to_csv(index=False)
        st.download_button(
            "⬇️  Export Detection Log (CSV)",
            data=csv,
            file_name="video_detections.csv",
            mime="text/csv",
        )
    else:
        st.info("No detections above the confidence threshold.")
