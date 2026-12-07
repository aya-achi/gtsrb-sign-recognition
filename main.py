"""
GTSRB Sign Recognition
Main Streamlit entry point.

Run:
    streamlit run main.py
"""

import sys
import os
from pathlib import Path

# Ensure project root is on the path
sys.path.insert(0, str(Path(__file__).parent))

import streamlit as st

# ── Page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="GTSRB Sign Recognition",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

from app.ui import (
    page_home,
    page_image,
    page_webcam,
    page_video,
    page_analytics,
    page_history,
    page_performance,
)
from app.ui.styles import inject_css

# ── Sidebar navigation ────────────────────────────────────────────────────────
PAGES = {
    "🏠  Home":               page_home,
    "🖼️  Upload Image":       page_image,
    "📡  Webcam Detection":   page_webcam,
    "📹  Video Detection":    page_video,
    "📊  Analytics":          page_analytics,
    "⚡  Model Performance":  page_performance,
    "📜  Prediction History": page_history,
}

with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding:1rem 0 0.5rem;">
      <div style="font-size:2.5rem;">🚦</div>
      <div style="font-family:'Orbitron',monospace; font-size:0.7rem;
                  color:#00ff88; letter-spacing:3px; margin-top:0.3rem;">
        GTSRB SIGN RECOGNITION
      </div>
      <div style="color:#555; font-size:0.65rem; margin-top:0.2rem;">
        v1.0.0 · Traffic Sign Recognition
      </div>
    </div>
    <hr style="border-color:#1a1a1a; margin:0.8rem 0 1rem;"/>
    """, unsafe_allow_html=True)

    selected = st.radio(
        "Navigation",
        list(PAGES.keys()),
        label_visibility="collapsed",
    )

    st.markdown("""
    <hr style="border-color:#1a1a1a; margin:1rem 0;"/>
    <div style="font-size:0.7rem; color:#333; text-align:center; padding-bottom:0.5rem;">
      Built with TensorFlow & Streamlit<br>
      ENSA Tanger · GTSRB dataset
    </div>
    """, unsafe_allow_html=True)

# ── Render page ───────────────────────────────────────────────────────────────
PAGES[selected].render()
