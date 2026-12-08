"""
Video page: recognise signs in an uploaded video, frame by frame.
"""

import os
import tempfile
import time

import cv2
import pandas as pd
import streamlit as st

from app.core.config import CONFIDENCE_THRESHOLD
from app.services.history import PredictionHistory
from app.ui.components import (
    empty_state, load_predictor, page_header, prediction_panel, section, stats,
)


def render():
    page_header("Video", "Upload a video to classify its frames one by one. "
                         "The sign should fill most of the picture.")

    uploaded = st.file_uploader("Video file (MP4, AVI, MOV or MKV, up to 200 MB)", type=["mp4", "avi", "mov", "mkv"])
    if uploaded is None:
        empty_state("No video yet", "The current frame and its prediction will appear here.")
        return

    c1, c2, c3 = st.columns(3, gap="large")
    skip = c1.slider("Analyse one frame in", 1, 10, 3, help="Higher is faster but can miss signs.")
    max_frames = c2.slider("Maximum number of frames", 50, 2000, 300)
    threshold = c3.slider("Confidence threshold", 10, 99, round(CONFIDENCE_THRESHOLD * 100),
                          format="%d%%",
                          help="Results below this confidence are not counted.") / 100

    if st.button("Analyse video", type="primary", icon=":material/play_arrow:"):
        st.session_state["video_summary"] = {"file": uploaded.file_id,
                                             **_process(uploaded, skip, max_frames, threshold)}
    summary = st.session_state.get("video_summary")
    if summary and summary["file"] == uploaded.file_id:
        _show_summary(summary)


def _process(uploaded, skip: int, max_frames: int, threshold: float) -> dict:
    predictor = load_predictor()
    history = PredictionHistory()

    with tempfile.NamedTemporaryFile(suffix=os.path.splitext(uploaded.name)[1],
                                     delete=False) as tmp:
        tmp.write(uploaded.getvalue())
    cap = cv2.VideoCapture(tmp.name)
    try:
        if not cap.isOpened():
            st.error("This video cannot be opened. Try an MP4 file.", icon=":material/error:")
            st.stop()

        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        total = min(total, max_frames) if total > 0 else max_frames
        progress = st.progress(0.0, text="Analysing the video")
        left, right = st.columns(2, gap="large")
        frame_slot, panel_slot = left.empty(), right.empty()

        rows, frame_idx, analysed = [], 0, 0
        start = time.perf_counter()
        while frame_idx < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % skip == 0:
                result = predictor.predict(frame)
                analysed += 1
                if result["confidence"] >= threshold:
                    rows.append((frame_idx, result["label"], result["confidence"] * 100))
                    history.add(result, source="video")
                frame_slot.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), width="stretch")
                panel_slot.html(prediction_panel(result, predictor.labels, threshold))
                progress.progress(min(frame_idx / total, 1.0),
                                  text=f"Frame {frame_idx} of {total}")
            frame_idx += 1
        progress.empty()
    finally:
        cap.release()
        os.unlink(tmp.name)

    return {"frames": frame_idx, "analysed": analysed, "rows": rows,
            "seconds": time.perf_counter() - start, "threshold": threshold}


def _show_summary(s: dict):
    section("Summary")
    stats([
        ("Frames read", s["frames"], f"{s['analysed']} analysed"),
        ("Confident predictions", len(s["rows"]), f"At {s['threshold']:.0%} confidence or more"),
        ("Processing time", f"{s['seconds']:.1f} s", "Display included"),
    ])
    if not s["rows"]:
        empty_state("No confident prediction",
                    "Lower the threshold, or use a video in which the sign is larger.")
        return

    df = pd.DataFrame(s["rows"], columns=["Frame", "Sign", "Confidence"])
    st.dataframe(df, width="stretch", hide_index=True, column_config={
        "Confidence": st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=100)})
    st.download_button("Download as CSV", data=df.round(1).to_csv(index=False),
                       file_name="video_predictions.csv", mime="text/csv",
                       icon=":material/download:")
