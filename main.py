"""
GTSRB Sign Recognition
Main Streamlit entry point.

Run:
    streamlit run main.py
"""

import sys
from pathlib import Path

# Ensure project root is on the path
sys.path.insert(0, str(Path(__file__).parent))

import streamlit as st

# ── Page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="GTSRB Sign Recognition",
    page_icon=":material/traffic:",
    layout="wide",
    initial_sidebar_state="auto",
)

from app.core.config import APP_NAME
from app.ui import (
    page_home,
    page_image,
    page_webcam,
    page_video,
    page_analytics,
    page_history,
    page_performance,
)
from app.ui.components import STOP_SIGN, load_css, svg_img

REPO_URL = "https://github.com/aya-achi/gtsrb-sign-recognition"
GITHUB_ICON = svg_img(
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16" fill="#FFFFFF"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 '
    '6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23'
    '-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66'
    '.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08'
    '-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27s1.36.09 2 .27c1.53-1.04 2.2-.82 2.2-.82.44 '
    '1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 '
    '1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.01 8.01 0 0 0 16 8c0-4.42-3.58-8-8-8Z"/></svg>'
)

PAGES = [
    st.Page(page_home.render, title="Home", icon=":material/home:",
            url_path="home", default=True),
    st.Page(page_image.render, title="Image", icon=":material/image:", url_path="image"),
    st.Page(page_webcam.render, title="Webcam", icon=":material/photo_camera:", url_path="webcam"),
    st.Page(page_video.render, title="Video", icon=":material/movie:", url_path="video"),
    st.Page(page_performance.render, title="Performance", icon=":material/speed:",
            url_path="performance"),
    st.Page(page_analytics.render, title="Analytics", icon=":material/analytics:",
            url_path="analytics"),
    st.Page(page_history.render, title="History", icon=":material/history:", url_path="history"),
]

page = st.navigation(PAGES, position="hidden")
load_css()

with st.sidebar:
    st.html(f'<div class="brand">{STOP_SIGN}<span>{APP_NAME}</span></div>')
    for p in PAGES:
        st.page_link(p, width="stretch")
    st.html(
        f'<div class="side-foot"><a href="{REPO_URL}" target="_blank" rel="noopener">'
        f"{GITHUB_ICON}Source code on GitHub</a><br>ENSA Tanger<br>"
        "Aya Achi and Anass Ait Lahcen</div>"
    )

page.run()
