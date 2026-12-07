"""
Home / landing page.
"""

import streamlit as st
from app.ui.styles import inject_css


def render():
    inject_css()

    # ── Hero ─────────────────────────────────────────────────────────────────
    st.markdown("""
    <div style="text-align:center; padding: 2rem 0 1rem;">
      <h1 style="font-size:2.8rem; margin-bottom:0.3rem;">
        🚦 GTSRB Sign Recognition
      </h1>
      <p style="font-family:'Orbitron',monospace; font-size:1.1rem;
                color:#00aaff; letter-spacing:4px; margin-top:0;">
        TRAFFIC SIGN RECOGNITION SYSTEM
      </p>
      <p style="color:#8892a4; max-width:680px; margin:1rem auto 0;
                font-size:0.95rem; line-height:1.6;">
        An AI-powered computer vision system trained to detect and classify
        GTSRB traffic signs in real time using deep convolutional neural
        networks.
      </p>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # ── Feature cards ─────────────────────────────────────────────────────────
    cols = st.columns(4)
    features = [
        ("🖼️", "Image Detection",   "Upload any photo and get instant predictions with confidence scores."),
        ("📹", "Video Analysis",     "Process entire video files and export annotated results."),
        ("📡", "Webcam Streaming",   "Real-time detection from your webcam with bounding box overlay."),
        ("📊", "Analytics",          "Training curves, confusion matrix, and performance metrics."),
    ]
    for col, (icon, title, desc) in zip(cols, features):
        col.markdown(f"""
        <div class="glass-card" style="text-align:center; height:160px;">
          <div style="font-size:2rem;">{icon}</div>
          <div style="font-family:'Orbitron',monospace; font-size:0.72rem;
                      color:#00ff88; letter-spacing:1px; margin:0.5rem 0 0.4rem;">
            {title}
          </div>
          <div style="color:#8892a4; font-size:0.8rem; line-height:1.4;">
            {desc}
          </div>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    # ── Technology stack ──────────────────────────────────────────────────────
    st.markdown("### ⚙️ Technology Stack")
    tech_cols = st.columns(3)
    stack = [
        ("🧠 AI / ML", ["TensorFlow 2.x", "Keras", "Scikit-learn", "NumPy"]),
        ("👁️ Vision",  ["OpenCV", "Pillow"]),
        ("📈 Viz / UI", ["Streamlit", "Plotly", "Matplotlib", "Seaborn"]),
    ]
    for col, (cat, items) in zip(tech_cols, stack):
        col.markdown(f"""
        <div class="glass-card">
          <div style="font-family:'Orbitron',monospace; font-size:0.7rem;
                      color:#00aaff; letter-spacing:1px; margin-bottom:0.8rem;">
            {cat}
          </div>
          {"".join(f'<div style="padding:3px 0; color:#ccc; font-size:0.85rem;">• {i}</div>' for i in items)}
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    # ── Quick-start guide ─────────────────────────────────────────────────────
    st.markdown("### 🚀 Quick Start")
    st.markdown("""
    ```bash
    # 1. Install dependencies
    pip install -r requirements.txt

    # 2. Download & preprocess dataset (GTSRB)
    python training/preprocess.py --src dataset/downloads/GTSRB

    # 3. Train the model
    python training/train.py --epochs 50

    # 4. Launch the dashboard
    streamlit run main.py
    ```
    """)

    st.markdown("""
    <div style="text-align:center; color:#555; font-size:0.78rem; margin-top:2rem;">
      GTSRB Sign Recognition · v1.0.0 · Built with ❤️ using TensorFlow & Streamlit
    </div>
    """, unsafe_allow_html=True)
