"""
Analytics page – model performance, training curves, confusion matrix.
"""

import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
from PIL import Image

from app.ui.styles import inject_css
from app.core.config import RESULTS_DIR, MODELS_DIR, MODEL_PATH, MODEL_SUFFIX


# ── Helpers ───────────────────────────────────────────────────────────────────

def _load_report(name: str, dataset: str = "") -> dict | None:
    """Read a JSON report of the model in use (see MODEL_SUFFIX)."""
    path = RESULTS_DIR / "reports" / f"{name}{MODEL_SUFFIX}{dataset}.json"
    if path.exists():
        return json.loads(path.read_text())
    return None


def _plotly_dark_layout() -> dict:
    return dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#ccc", size=12),
        margin=dict(l=40, r=20, t=40, b=40),
        xaxis=dict(gridcolor="#222", zeroline=False),
        yaxis=dict(gridcolor="#222", zeroline=False),
    )


def _gauge(value: float, title: str, color: str = "#00ff88") -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=round(value * 100, 1),
        number={"suffix": "%", "font": {"size": 28, "color": color}},
        title={"text": title, "font": {"size": 13, "color": "#aaa"}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#444"},
            "bar":  {"color": color},
            "bgcolor": "#111",
            "bordercolor": "#333",
            "steps": [
                {"range": [0, 60],  "color": "#1a1a1a"},
                {"range": [60, 80], "color": "#1a2a1a"},
                {"range": [80, 100],"color": "#1a3a1a"},
            ],
            "threshold": {"line": {"color": "#fff", "width": 2},
                          "thickness": 0.75, "value": 90},
        },
    ))
    fig.update_layout(height=220, **_plotly_dark_layout())
    return fig


# ── Main render ───────────────────────────────────────────────────────────────

def render():
    inject_css()
    st.title("📊  Model Analytics")
    st.markdown(
        '<p style="color:#8892a4;">Training performance, evaluation metrics, and model insights.</p>',
        unsafe_allow_html=True,
    )
    st.divider()

    report = _load_report("training_report")
    internal = _load_report("metrics")
    official = _load_report("metrics", "_official")

    # ── Accuracy gauges ───────────────────────────────────────────────────────
    gauges = []
    if report:
        gauges.append((report["best_val_acc"], "Best Val Accuracy", "#ffd93d"))
    if internal:
        gauges.append((internal["accuracy"], "Internal Test Accuracy", "#00aaff"))
    if official:
        gauges.append((official["accuracy"], "Official Test Accuracy", "#00ff88"))
        gauges.append((official["macro_f1"], "Official Test Macro F1", "#ff6b6b"))

    if gauges:
        st.markdown("### 🎯 Accuracy Overview")
        for i, (col, g) in enumerate(zip(st.columns(len(gauges)), gauges)):
            with col:
                st.plotly_chart(_gauge(*g), use_container_width=True, key=f"g{i}")
    if report:
        epochs = report.get("epochs_trained")
        if epochs is None:
            epochs = report["head_epochs"] + report["finetune_epochs"]
        st.markdown(
            f'<div style="text-align:center; color:#555; font-size:0.8rem;">'
            f'{MODEL_PATH.name} · trained for {epochs} epochs</div>',
            unsafe_allow_html=True,
        )
    if gauges:
        st.divider()
    else:
        st.info(f"⚠️  No reports found for {MODEL_PATH.name}. "
                "Run `python training/evaluate.py` first.")

    # ── Training curves ───────────────────────────────────────────────────────
    curves_path = RESULTS_DIR / "plots" / f"training_curves{MODEL_SUFFIX}.png"
    if curves_path.exists():
        st.markdown("### 📈 Training Curves")
        st.image(str(curves_path), use_container_width=True)
        st.divider()
    else:
        st.markdown("### 📈 Training Curves")
        st.markdown('<div style="color:#555; padding:1rem;">No training curves found.</div>',
                    unsafe_allow_html=True)

    # ── Confusion matrix and classification report, per test set ──────────────
    for title, dataset in [("Official GTSRB test set", "_official"),
                           ("Internal test split", "")]:
        cm_path = RESULTS_DIR / "plots" / f"confusion_matrix{MODEL_SUFFIX}{dataset}.png"
        cr_path = RESULTS_DIR / "reports" / f"classification_report{MODEL_SUFFIX}{dataset}.txt"
        if cm_path.exists():
            st.markdown(f"### 🔲 Confusion Matrix: {title}")
            st.image(str(cm_path), use_container_width=True)
        if cr_path.exists():
            st.markdown(f"### 📝 Classification Report: {title}")
            st.code(cr_path.read_text(encoding="utf-8"), language="text")
        if cm_path.exists() or cr_path.exists():
            st.divider()

    # ── Model info ────────────────────────────────────────────────────────────
    model_path = MODEL_PATH
    st.markdown("### 🗂️ Model Info")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(f"""
        <div class="glass-card">
          <div style="font-family:'Orbitron',monospace; font-size:0.65rem;
                      color:#8892a4; letter-spacing:2px; margin-bottom:0.6rem;">
            FILE
          </div>
          <div style="color:#ccc; font-size:0.85rem;">
            {'✅  ' + str(model_path) if model_path.exists() else '❌  Model not found'}
          </div>
          {"<div style='color:#555; font-size:0.75rem; margin-top:0.4rem;'>"
            + f"Size: {model_path.stat().st_size / 1e6:.1f} MB</div>"
            if model_path.exists() else ""}
        </div>
        """, unsafe_allow_html=True)

    with col_b:
        labels_path = MODELS_DIR / "labels.json"
        if labels_path.exists():
            labels = json.loads(labels_path.read_text())
            st.markdown(f"""
            <div class="glass-card">
              <div style="font-family:'Orbitron',monospace; font-size:0.65rem;
                          color:#8892a4; letter-spacing:2px; margin-bottom:0.6rem;">
                CLASSES
              </div>
              <div style="color:#00ff88; font-size:1.4rem; font-family:'Orbitron',monospace;">
                {len(labels)}
              </div>
              <div style="color:#555; font-size:0.75rem;">traffic sign categories</div>
            </div>
            """, unsafe_allow_html=True)
