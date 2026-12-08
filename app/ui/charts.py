"""
Plotly charts, all with the same palette and layout.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

BLUE, AMBER = "#0B5CAD", "#C77700"
INK, MUTED, LINE = "#16212E", "#51606F", "#D5DBE1"
MODEL_COLORS = {"v2": BLUE, "v1": AMBER}
SEQUENTIAL = [[0, "#FFFFFF"], [0.02, "#DCE9F6"], [0.25, "#8DB8E2"], [0.6, "#2F7CC7"], [1, "#083F78"]]


def _style(fig: go.Figure, height: int, **layout) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Barlow, sans-serif", size=14, color=INK),
        margin=dict(l=8, r=16, t=48, b=8),
        legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom",
                    font=dict(size=14, color=INK), bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor=LINE,
                        font=dict(family="Barlow, sans-serif", color=INK)),
        barcornerradius=4,
    )
    axis = dict(gridcolor=LINE, linecolor=LINE, zeroline=False, automargin=True,
                tickfont=dict(color=MUTED, size=13), title_font=dict(color=MUTED, size=14))
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    fig.update_layout(**layout)
    return fig


def show(fig: go.Figure, key: str):
    st.plotly_chart(fig, width="stretch", key=key, theme=None,
                    config={"displayModeBar": False})


def model_comparison(groups: list[str], values: dict[str, list[float]],
                     percent: bool) -> go.Figure:
    """Grouped bars, one colour per model. Values are between 0 and 1."""
    fig = go.Figure()
    fmt = ".2%" if percent else ".3f"
    for name, vals in values.items():
        fig.add_bar(name=name, x=groups, y=vals, marker_color=MODEL_COLORS[name], width=0.22,
                    text=[f"{v:{fmt}}" for v in vals], textposition="outside", cliponaxis=False,
                    hovertemplate=f"{name}, %{{x}}: %{{y:{fmt}}}<extra></extra>")
    fig.update_yaxes(range=[0, 1.05], tickformat=".0%" if percent else ".2f", dtick=0.25)
    fig.update_xaxes(showgrid=False)
    return _style(fig, 340, barmode="group", bargap=0.5)


def horizontal_bars(names: list[str], values: list, hover: str) -> go.Figure:
    fig = go.Figure(go.Bar(
        x=values, y=names, orientation="h", marker_color=BLUE, width=0.55,
        text=values, textposition="outside", cliponaxis=False,
        hovertemplate=hover + "<extra></extra>",
    ))
    _style(fig, 60 + 38 * len(names), margin=dict(l=8, r=40, t=8, b=8))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(color=INK, size=14))
    return fig


def training_curve(df: pd.DataFrame, column: str, percent: bool) -> go.Figure:
    """Training and validation curves, with the start of fine-tuning marked."""
    fig = go.Figure()
    fmt = ".1%" if percent else ".3f"
    for name, col, color in [("Validation", f"val_{column}", BLUE), ("Training", column, AMBER)]:
        fig.add_scatter(x=df["epoch"], y=df[col], name=name, mode="lines",
                        line=dict(color=color, width=2),
                        hovertemplate=f"{name}: %{{y:{fmt}}}<extra></extra>")
    _style(fig, 340, hovermode="x unified")
    start = (df["stage"] == "head").sum() + 0.5
    fig.add_vline(x=start, line=dict(color=MUTED, width=1))
    fig.add_annotation(x=start, y=0 if percent else 1, yref="paper", text="Fine-tuning starts",
                       showarrow=False, xanchor="left", yanchor="bottom" if percent else "top",
                       xshift=6, font=dict(color=MUTED, size=13))
    fig.update_xaxes(title="Epoch", showgrid=False)
    fig.update_yaxes(tickformat=".0%" if percent else ".1f")
    return fig


def confusion_heatmap(cm: np.ndarray, names: list[str], errors_only: bool) -> go.Figure:
    """Share of each true class predicted as each class, in %."""
    share = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    z = share.copy()
    if errors_only:
        np.fill_diagonal(z, np.nan)
    n = len(names)
    hover = [[f"True: {names[i]}<br>Predicted: {names[j]}<br>{cm[i, j]} of {cm[i].sum()} images"
              f" ({share[i, j]:.1%})" for j in range(n)] for i in range(n)]
    fig = go.Figure(go.Heatmap(
        z=z, text=hover, hovertemplate="%{text}<extra></extra>", colorscale=SEQUENTIAL,
        zmin=0, zmax=float(np.nanmax(z)) or 1, xgap=1, ygap=1,
        colorbar=dict(tickformat=".0%", thickness=12, outlinewidth=0,
                      tickfont=dict(color=MUTED)),
    ))
    _style(fig, 860, margin=dict(l=8, r=8, t=8, b=8))
    ticks = dict(tickmode="array", tickvals=list(range(n)), ticktext=names, showgrid=False,
                 tickfont=dict(color=MUTED, size=11))
    fig.update_xaxes(tickangle=-90, **ticks)
    fig.update_yaxes(autorange="reversed", **ticks)
    return fig
