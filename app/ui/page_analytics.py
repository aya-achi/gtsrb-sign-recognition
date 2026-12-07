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
from app.core.config import RESULTS_DIR, MODELS_DIR


# ── Helpers ───────────────────────────────────────────────────────────────────

def _load_training_report() -> dict | None:
    path = RESULTS_DIR / "reports" / "training_report.json"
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

    report = _load_training_report()

    # ── Accuracy gauges ───────────────────────────────────────────────────────
    if report:
        st.markdown("### 🎯 Accuracy Overview")
        g1, g2, g3, g4 = st.columns(4)
        with g1:
            st.plotly_chart(_gauge(report["final_train_acc"], "Train Accuracy"),
                            use_container_width=True, key="g1")
        with g2:
            st.plotly_chart(_gauge(report["final_val_acc"], "Val Accuracy",
                                   "#00aaff"),
                            use_container_width=True, key="g2")
        with g3:
            st.plotly_chart(_gauge(report["best_val_acc"], "Best Val Acc",
                                   "#ffd93d"),
                            use_container_width=True, key="g3")
        with g4:
            st.plotly_chart(_gauge(report["test_accuracy"], "Test Accuracy",
                                   "#ff6b6b"),
                            use_container_width=True, key="g4")

        st.markdown(
            f'<div style="text-align:center; color:#555; font-size:0.8rem;">'
            f'Trained for {report["epochs_trained"]} epochs</div>',
            unsafe_allow_html=True,
        )
        st.divider()
    else:
        st.info("⚠️  No training report found. Train the model first: `python training/train.py`")

    # ── Training curves ───────────────────────────────────────────────────────
    curves_path = RESULTS_DIR / "plots" / "training_curves.png"
    if curves_path.exists():
        st.markdown("### 📈 Training Curves")
        st.image(str(curves_path), use_container_width=True)
        st.divider()
    else:
        st.markdown("### 📈 Training Curves")
        st.markdown('<div style="color:#555; padding:1rem;">No training curves found.</div>',
                    unsafe_allow_html=True)

    # ── Confusion matrix ──────────────────────────────────────────────────────
    cm_path = RESULTS_DIR / "plots" / "confusion_matrix.png"
    if cm_path.exists():
        st.markdown("### 🔲 Confusion Matrix")
        st.image(str(cm_path), use_container_width=True)
        st.divider()

    # ── Classification report ─────────────────────────────────────────────────
    cr_path = RESULTS_DIR / "reports" / "classification_report.txt"
    if cr_path.exists():
        st.markdown("### 📝 Classification Report")
        st.code(cr_path.read_text(), language="text")
        st.divider()

    # ── Model info ────────────────────────────────────────────────────────────
    model_path = MODELS_DIR / "best_model.h5"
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
