"""
Model Performance page – architecture, hyperparameters and measured result.
"""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from app.ui.styles import inject_css
from app.core.config import MODELS_DIR, MODEL_PATH, MODEL_SUFFIX, RESULTS_DIR


def _load_labels() -> dict:
    path = MODELS_DIR / "labels.json"
    if path.exists():
        return {int(k): v for k, v in json.loads(path.read_text()).items()}
    return {}


# Training settings that differ between the two models
V1_SETTINGS = {
    "base":     "ImageNet weights, frozen",
    "lr":       "0.001 (ReduceLR × 0.5)",
    "augment":  "Flip, Rotate ±36°, Zoom, Shift, Brightness, Contrast",
    "stopping": "patience = 10 epochs",
    "weights":  "None",
}
V2_SETTINGS = {
    "base":     "ImageNet weights, top 50 layers fine-tuned (BatchNorm frozen)",
    "lr":       "0.001 (head), then 0.00001 (fine-tuning)",
    "augment":  "Rotate ±10°, Zoom, Shift, Brightness, Contrast (no flip)",
    "stopping": "patience = 3 (head), 4 (fine-tuning)",
    "weights":  "Square-root balanced",
}


def _load_results() -> pd.DataFrame:
    """Measured results of v1 and v2, read from the evaluation reports."""
    rows = []
    for model, suffix in [("v2 (best_model_v2.h5)", "_v2"), ("v1 (best_model.h5)", "")]:
        for title, dataset in [("Official GTSRB", "_official"), ("Internal split (optimistic)", "")]:
            path = RESULTS_DIR / "reports" / f"metrics{suffix}{dataset}.json"
            if path.exists():
                m = json.loads(path.read_text())
                rows.append((model, title, f"{m['images']:,}",
                             f"{m['accuracy']:.2%}", f"{m['macro_f1']:.4f}"))
    return pd.DataFrame(rows, columns=["Model", "Test set", "Images",
                                       "Accuracy", "Macro F1"])


def render():
    inject_css()
    st.title("⚡  Model Performance")
    st.markdown(
        '<p style="color:#8892a4;">Architecture details, hyperparameters, and measured test accuracy.</p>',
        unsafe_allow_html=True,
    )
    st.divider()

    labels = _load_labels()
    cfg = V2_SETTINGS if MODEL_SUFFIX == "_v2" else V1_SETTINGS
    st.markdown(f"Model in use: `{MODEL_PATH.name}`")

    # ── Architecture overview ─────────────────────────────────────────────────
    st.markdown("### 🏗️ Model Architecture (MobileNetV2)")
    arch_data = [
        ("Input Layer",          "224×224×3", "–",     "RGB scaled to [-1, 1]"),
        ("MobileNetV2 base",     "7×7×1280",  "–",     cfg["base"]),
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
        ("Learning Rate",  cfg["lr"]),
        ("Batch Size",     "32"),
        ("Input Size",     "224 × 224 pixels"),
        ("Augmentation",   cfg["augment"]),
        ("Regularisation", "Dropout"),
        ("Early Stopping", cfg["stopping"]),
        ("Class Weights",  cfg["weights"]),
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
    st.markdown("### 🎯 Measured Results")
    st.dataframe(_load_results(), use_container_width=True, hide_index=True)
    st.markdown(
        "The official test set is the main result. The internal split is optimistic: "
        "it is a random 15% of the GTSRB training images and can contain "
        "near-copies of training photos."
    )
    st.caption("ℹ️ Per-class precision, recall and F1 are on the Analytics page.")
