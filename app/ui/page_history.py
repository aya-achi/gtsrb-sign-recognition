"""
History page: every prediction saved by the Image, Webcam and Video pages.
"""

import pandas as pd
import streamlit as st

from app.services.history import PredictionHistory
from app.ui import charts
from app.ui.components import empty_state, page_header, section, stats


def render():
    page_header("History", "Predictions made on the Image, Webcam and Video pages. "
                           "They are stored on this computer only.")

    history = PredictionHistory()
    records = history.get_all()
    if not records:
        empty_state("No predictions yet", "Open the Image page and upload a sign to start.")
        return

    s = history.get_stats()
    stats([
        ("Predictions", f"{s['total']:,}", "Since the history was last cleared"),
        ("Average confidence", f"{s['avg_confidence']:.1f}%", "Confidence is not accuracy"),
        ("Highest confidence", f"{s['max_confidence']:.1f}%", f"Lowest {s['min_confidence']:.1f}%"),
    ])

    left, right = st.columns(2, gap="large")
    with left:
        section("Most predicted signs")
        names, counts = zip(*s["top_labels"])
        charts.show(charts.horizontal_bars(list(names), list(counts), "%{y}: %{x}"), key="top_signs")
    with right:
        section("Where they came from")
        src = sorted(s["source_dist"].items(), key=lambda kv: -kv[1])
        charts.show(charts.horizontal_bars([k.capitalize() for k, _ in src],
                                           [v for _, v in src], "%{y}: %{x}"), key="sources")

    section("All predictions")
    df = pd.DataFrame(records)[["timestamp", "source", "label", "confidence", "inference_ms"]]
    df.columns = ["Date", "Source", "Sign", "Confidence", "Time (ms)"]
    df["Date"] = pd.to_datetime(df["Date"])
    df["Source"] = df["Source"].str.capitalize()
    df = df.sort_values("Date", ascending=False)
    st.dataframe(df, width="stretch", hide_index=True, height=400, column_config={
        "Date": st.column_config.DatetimeColumn(format="YYYY-MM-DD HH:mm"),
        "Confidence": st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=100),
        "Time (ms)": st.column_config.NumberColumn(format="%.0f"),
    })

    with st.container(horizontal=True):
        st.download_button("Download as CSV", data=df.to_csv(index=False),
                           file_name="prediction_history.csv", mime="text/csv",
                           icon=":material/download:")
        with st.popover("Clear history", icon=":material/delete:"):
            st.write("This deletes every saved prediction. It cannot be undone.")
            if st.button("Delete all predictions", type="primary"):
                history.clear()
                st.rerun()
