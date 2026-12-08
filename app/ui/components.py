"""
Visual components shared by the pages. Their styles are in styles.css.
"""

import base64
import hashlib
import io
from html import escape
from pathlib import Path

import numpy as np
import streamlit as st

from app.core.config import CONFIDENCE_THRESHOLD
from app.services.history import PredictionHistory
from app.services.predictor import TrafficSignPredictor
from app.utils.image_utils import cv2_to_pil


def svg_img(svg: str) -> str:
    """SVG as an <img> tag, because st.html removes inline <svg> elements."""
    data = base64.b64encode(svg.encode()).decode()
    return f'<img alt="" src="data:image/svg+xml;base64,{data}">'


STOP_SIGN = svg_img(
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">'
    '<polygon points="30,2 70,2 98,30 98,70 70,98 30,98 2,70 2,30" fill="#FFFFFF"/>'
    '<polygon points="32,7 68,7 93,32 93,68 68,93 32,93 7,68 7,32" fill="#B3261E"/>'
    '<text x="50" y="60" text-anchor="middle" font-family="Barlow, Arial, sans-serif" '
    'font-size="28" font-weight="700" fill="#FFFFFF">STOP</text></svg>'
)


def load_css():
    """Load the stylesheet. Called once per run, in main.py."""
    st.html(Path(__file__).with_name("styles.css"))


def page_header(title: str, lead: str):
    st.title(title, anchor=False)
    st.html(f'<p class="lead">{escape(lead)}</p>')


def section(title: str, note: str = ""):
    st.header(title, anchor=False)
    if note:
        st.html(f'<p class="note">{escape(note)}</p>')


def stats_html(items: list[tuple], main_first: bool = False) -> str:
    """Grid of figures. Each item is (label, value, note)."""
    cards = "".join(
        f'<div class="stat{" main" if main_first and i == 0 else ""}">'
        f'<div class="stat-label">{escape(str(label))}</div>'
        f'<div class="stat-value">{escape(str(value))}</div>'
        f'<div class="stat-note">{escape(str(note))}</div></div>'
        for i, (label, value, note) in enumerate(items)
    )
    return f'<div class="stats">{cards}</div>'


def stats(items: list[tuple], main_first: bool = False):
    st.html(stats_html(items, main_first))


def empty_state(title: str, text: str):
    st.html(f'<div class="empty"><b>{escape(title)}</b>{escape(text)}</div>')


def table(columns: list[str], rows: list[list], numeric: set[int] = frozenset(),
          worse: set[tuple] = frozenset()):
    """Small static table. `worse` lists the (row, column) cells shown in red."""
    def cls(col, row=None):
        names = ["num"] if col in numeric else []
        names += ["worse"] if (row, col) in worse else []
        return f' class="{" ".join(names)}"' if names else ""

    head = "".join(f"<th{cls(c)}>{escape(name)}</th>" for c, name in enumerate(columns))
    body = "".join(
        "<tr>" + "".join(f"<td{cls(c, r)}>{escape(str(v))}</td>" for c, v in enumerate(row)) + "</tr>"
        for r, row in enumerate(rows)
    )
    st.html(f'<div class="tbl-wrap"><table class="tbl"><thead><tr>{head}</tr></thead>'
            f"<tbody>{body}</tbody></table></div>")


# ── Prediction (Image, Webcam and Video pages) ────────────────────────────────

def load_predictor() -> TrafficSignPredictor:
    """Return the loaded predictor, or stop the page with a clear message."""
    predictor = TrafficSignPredictor()
    try:
        with st.spinner("Loading the model"):
            predictor.load()
    except FileNotFoundError as e:
        st.error(str(e), icon=":material/error:")
        st.stop()
    return predictor


def prediction_panel(result: dict, labels: dict,
                     threshold: float = CONFIDENCE_THRESHOLD) -> str:
    """HTML of the result: sign name, confidence, low-confidence warning, top 5."""
    conf, probs = result["confidence"], result["all_probs"]
    low = conf < threshold
    warning = (
        '<div class="pred-warn" role="alert"><b>Low confidence, do not rely on this result.</b> '
        f"The model is below the {threshold:.0%} threshold. Try a sharper image "
        "in which the sign fills most of the frame.</div>" if low else ""
    )
    top = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)[:5]
    rows = "".join(
        f'<div class="top5-row"><div class="top5-text"><span>{escape(labels.get(i, str(i)))}</span>'
        f"<span>{probs[i]:.1%}</span></div>"
        f'<div class="track"><div class="fill" style="width:{probs[i] * 100:.2f}%"></div></div></div>'
        for i in top
    )
    return (
        f'<div class="panel{" low" if low else ""}">'
        '<div class="stat-label">Predicted sign</div>'
        f'<div class="pred-name">{escape(result["label"])}</div>'
        f'<div class="pred-conf"><b>{conf:.1%}</b> confidence</div>'
        f'<div class="stat-note">Computed in {result["inference_ms"]:.0f} ms</div>{warning}'
        f'<div class="top5"><div class="top5-title">Five most likely signs</div>{rows}</div></div>'
    )


def show_prediction(cv2_img: np.ndarray, source: str, threshold: float = CONFIDENCE_THRESHOLD):
    """Recognise the sign, log it, then show the result and the download button."""
    predictor = load_predictor()

    # Predict and log each image once, not at every rerun of the page
    key = hashlib.sha1(cv2_img.tobytes()).hexdigest()
    cached = st.session_state.get(f"{source}_prediction")
    if cached is None or cached["key"] != key:
        with st.spinner("Recognising the sign"):
            # The first call also starts TensorFlow: keep that out of the measured time
            predictor.predict(np.zeros((32, 32, 3), np.uint8))
            cached = {"key": key, "result": predictor.predict(cv2_img), "logged": False}
        st.session_state[f"{source}_prediction"] = cached
    result = cached["result"]
    if not cached["logged"] and (source == "image" or result["confidence"] >= threshold):
        PredictionHistory().add(result, source=source)
        cached["logged"] = True

    st.html(prediction_panel(result, predictor.labels, threshold))
    buf = io.BytesIO()
    cv2_to_pil(predictor.draw_prediction_overlay(
        cv2_img, result["label"], result["confidence"])).save(buf, format="PNG")
    st.download_button("Download annotated image", data=buf.getvalue(),
                       file_name=f"{source}_prediction.png", mime="image/png",
                       icon=":material/download:")
