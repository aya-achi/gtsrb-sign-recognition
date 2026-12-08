"""
Home page: what the project does, key figures and how it works.
"""

import streamlit as st

from app.core.config import IMG_SIZE, NUM_CLASSES
from app.ui import results
from app.ui.components import STOP_SIGN, section, stats, svg_img

PIPELINE = [
    ('<rect x="4" y="6" width="26" height="22" rx="3"/><circle cx="12" cy="14" r="2.5"/>'
     '<path d="M5 25l8-7 5 4 5-6 6 7"/>',
     "Image", "A photo, a webcam capture or a video frame"),
    ('<path d="M12 4H4v8M22 30h8v-8M4 4l10 10M30 30L20 20"/>',
     "Preprocessing", f"Resized to {IMG_SIZE[0]} × {IMG_SIZE[1]} pixels, scaled to [-1, 1]"),
    ('<circle cx="7" cy="9" r="3"/><circle cx="7" cy="25" r="3"/><circle cx="27" cy="17" r="3"/>'
     '<path d="M10 10l14 6M10 24l14-6"/>',
     "MobileNetV2", "Neural network pretrained on ImageNet, then trained on GTSRB"),
    ('<path d="M5 8h24M5 17h15M5 26h8"/>',
     "Prediction", f"A score for each of the {NUM_CLASSES} signs; the highest one wins"),
]


def render():
    st.html(
        '<div class="board"><div class="board-in"><div><h1>GTSRB Sign Recognition</h1>'
        "<p>Show it a German traffic sign. It tells you which of the "
        f"{NUM_CLASSES} signs it is, and how sure it is.</p></div>{STOP_SIGN}</div></div>"
    )

    official, internal = (results.metrics(d) for d in results.DATASETS)
    speed = results.latency()

    cards = []
    if official:
        cards += [
            ("Official test accuracy", f"{official['accuracy']:.2%}",
             f"On {official['images']:,} images never used for training"),
            ("Official macro F1", f"{official['macro_f1']:.3f}", "Every sign counts equally"),
        ]
    cards.append(("Signs recognised", NUM_CLASSES, "All GTSRB classes"))
    if speed:
        cards.append(("Time per image", f"{speed['median_ms']:.0f} ms",
                      f"Median on CPU ({speed['cpu'].split(',')[0]})"))

    section("Key figures")
    stats(cards, main_first=bool(official))
    if internal:
        st.html(f'<p class="note">Our internal split gives {internal["accuracy"]:.2%}, but that '
                "score is optimistic: it can contain near-copies of training photos.</p>")

    section("How it works")
    steps = "".join(
        "<li>" + svg_img('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 34 34" fill="none" '
                         f'stroke="#0B5CAD" stroke-width="2.2">{icon}</svg>') + f"<b>{title}</b>"
        f"<span>{text}</span></li>" for icon, title, text in PIPELINE
    )
    st.html(f'<ol class="pipe">{steps}</ol>')
    st.html('<p class="note">The model classifies the whole image and does not locate signs, '
            "so the sign should fill most of the frame.</p>")
