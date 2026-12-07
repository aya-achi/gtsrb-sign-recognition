"""
Model Performance page – architecture, hyperparameters and measured result.
"""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from app.ui.styles import inject_css
from app.core.config import MODELS_DIR


def _load_labels() -> dict:
    path = MODELS_DIR / "labels.json"
    if path.exists():
        return {int(k): v for k, v in json.loads(path.read_text()).items()}
    return {}


def render():
    inject_css()
    st.title("⚡  Model Performance")
    st.markdown(
        '<p style="color:#8892a4;">Architecture details, hyperparameters, and measured test accuracy.</p>',
        unsafe_allow_html=True,
    )
    st.divider()

    labels = _load_labels()

    # ── Architecture overview ─────────────────────────────────────────────────
    st.markdown("### 🏗️ Model Architecture (MobileNetV2)")
    arch_data = [
        ("Input Layer",          "224×224×3", "–",     "RGB scaled to [-1, 1]"),
        ("MobileNetV2 base",     "7×7×1280",  "–",     "ImageNet weights, frozen"),
        ("GlobalAvgPool",        "1280",      "–",     "Dropout 0.30"),
        ("Dense + ReLU",         "256",       "256",   "Dropout 0.20"),
        ("Output (Softmax)",     str(len(labels) or 43), str(len(labels) or 43), "Categorical"),
    ]
    df_arch = pd.DataFrame(arch_data,
                           columns=["Layer", "Output Shape", "Filters/Units", "Notes"])
    st.dataframe(df_arch, use_container_width=True, hide_index=True)

    st.divider()

    # ── Training hyper-params ─────────────────────────────────────────────────
    st.markdown("### ⚙️ Hyperparameters")
    col_h1, col_h2 = st.columns(2)
    hp = [
        ("Optimiser",      "Adam"),
        ("Learning Rate",  "0.001 (ReduceLR × 0.5)"),
        ("Batch Size",     "32"),
        ("Input Size",     "224 × 224 pixels"),
        ("Augmentation",   "Flip, Rotate ±36°, Zoom, Shift, Brightness, Contrast"),
        ("Regularisation", "Dropout"),
        ("Early Stopping", "patience = 10 epochs"),
        ("Loss Function",  "Sparse Categorical Cross-Entropy"),
    ]
    for i, (k, v) in enumerate(hp):
        col = col_h1 if i % 2 == 0 else col_h2
        col.markdown(f"""
        <div style="display:flex; justify-content:space-between;
                    border-bottom:1px solid #1a1a1a; padding:0.4rem 0.2rem;
                    font-size:0.85rem;">
          <span style="color:#8892a4;">{k}</span>
          <span style="color:#00ff88; font-family:'Orbitron',monospace;
                       font-size:0.72rem;">{v}</span>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    # ── Measured result ───────────────────────────────────────────────────────
    st.markdown("### 🎯 Measured Result")
    st.markdown(
        "**93% test accuracy** on 5,882 held-out GTSRB images "
        "(original training report: 93.44%)."
    )
    st.caption("ℹ️ Per-class precision, recall and F1 are on the Analytics page.")
