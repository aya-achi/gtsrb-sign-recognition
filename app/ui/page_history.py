"""
Prediction History page.
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.ui.styles import inject_css
from app.services.history import PredictionHistory


def render():
    inject_css()
    st.title("📜  Prediction History")
    st.markdown(
        '<p style="color:#8892a4;">Complete log of all predictions made during this session and previous ones.</p>',
        unsafe_allow_html=True,
    )
    st.divider()

    history = PredictionHistory()
    records = history.get_all()

    if not records:
        st.markdown("""
        <div style="text-align:center; padding:3rem; color:#555;">
          <div style="font-size:3rem;">📭</div>
          <div style="margin-top:0.5rem;">No predictions yet. Upload an image to begin.</div>
        </div>
        """, unsafe_allow_html=True)
        return

    stats = history.get_stats()

    # ── Stats row ─────────────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Predictions",  stats["total"])
    c2.metric("Avg. Confidence",    f"{stats['avg_confidence']:.1f}%")
    c3.metric("Highest Confidence", f"{stats['max_confidence']:.1f}%")
    c4.metric("Sources Used",       len(stats["source_dist"]))

    st.divider()

    # ── Charts ────────────────────────────────────────────────────────────────
    ch1, ch2 = st.columns(2)

    with ch1:
        # Top labels bar chart
        top = stats["top_labels"]
        if top:
            labels_, counts_ = zip(*top)
            fig = go.Figure(go.Bar(
                x=list(counts_),
                y=list(labels_),
                orientation="h",
                marker=dict(
                    color=list(range(len(counts_))),
                    colorscale="Teal",
                    line=dict(width=0),
                ),
            ))
            fig.update_layout(
                title="Top Predicted Signs",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#ccc"),
                yaxis=dict(autorange="reversed", gridcolor="#222"),
                xaxis=dict(gridcolor="#222"),
                margin=dict(l=10, r=10, t=40, b=10),
                height=300,
            )
            st.plotly_chart(fig, use_container_width=True)

    with ch2:
        # Source distribution pie
        src = stats["source_dist"]
        if src:
            fig2 = go.Figure(go.Pie(
                labels=list(src.keys()),
                values=list(src.values()),
                hole=0.55,
                marker=dict(colors=["#00ff88", "#00aaff", "#ffd93d"],
                            line=dict(color="#111", width=2)),
            ))
            fig2.update_layout(
                title="Detection Source",
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#ccc"),
                margin=dict(l=10, r=10, t=40, b=10),
                height=300,
                legend=dict(bgcolor="rgba(0,0,0,0)"),
            )
            st.plotly_chart(fig2, use_container_width=True)

    st.divider()

    # ── Full log table ────────────────────────────────────────────────────────
    st.markdown("### 📋 Full Log")

    df = pd.DataFrame(records)
    df = df[["id", "timestamp", "source", "label", "confidence", "inference_ms"]]
    df.columns = ["ID", "Timestamp", "Source", "Sign", "Confidence (%)", "Inference (ms)"]
    df = df.sort_values("Timestamp", ascending=False).reset_index(drop=True)

    st.dataframe(
        df.style.background_gradient(subset=["Confidence (%)"], cmap="Greens"),
        use_container_width=True,
        height=400,
    )

    col_dl, col_clr = st.columns([3, 1])
    with col_dl:
        csv = df.to_csv(index=False)
        st.download_button(
            "⬇️  Export CSV",
            data=csv,
            file_name="prediction_history.csv",
            mime="text/csv",
        )
    with col_clr:
        if st.button("🗑️  Clear History", type="secondary"):
            history.clear()
            st.rerun()
