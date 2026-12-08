"""
Performance page: measured results of v1 and v2, left/right signs, training settings.
"""

import streamlit as st

from app.core.config import MODEL_PATH, NUM_CLASSES
from app.ui import charts, results
from app.ui.components import empty_state, page_header, section, stats, table

SETTINGS = [
    # (setting, v2, v1)
    ("MobileNetV2 base", "Top 50 layers fine-tuned, BatchNorm frozen", "Frozen"),
    ("Learning rate", "0.001 (head), then 0.00001 (fine-tuning)", "0.001"),
    ("Augmentation", "Rotation ±10°, zoom, shift, brightness, contrast",
     "Horizontal flip, rotation ±36°, zoom, shift, brightness, contrast"),
    ("Class weights", "Square-root balanced", "None"),
    ("Early stopping patience", "3 epochs (head), 4 epochs (fine-tuning)", "10 epochs"),
    ("Optimiser and batch size", "Adam, 32", "Adam, 32"),
]


def render():
    page_header("Performance", "How well the two versions of the model recognise signs. "
                               f"The app is using {MODEL_PATH.name}.")

    scores = {(m, d): results.metrics(d, suffix)
              for d in results.DATASETS for m, suffix in results.MODELS.items()}
    if any(s is None for s in scores.values()):
        empty_state("Some results are missing",
                    "Run training/evaluate.py for both models and both test sets.")
        return

    official, internal = results.DATASETS
    v2, v1 = scores["v2", official], scores["v1", official]
    stats([
        ("v2 accuracy, official test set", f"{v2['accuracy']:.2%}",
         f"{v2['correct']:,} of {v2['images']:,} images"),
        ("v2 macro F1, official test set", f"{v2['macro_f1']:.3f}", "Every sign counts equally"),
        ("v1 accuracy, official test set", f"{v1['accuracy']:.2%}",
         f"Macro F1 {v1['macro_f1']:.3f}"),
    ], main_first=True)

    # ── v1 and v2 on both test sets ───────────────────────────────────────────
    section("v2 compared with v1",
            "The official test set is the main result. The internal split is optimistic: it is a "
            "random 15% of the GTSRB training images and can contain near-copies of training photos.")
    groups = [official, f"{internal} (optimistic)"]
    for col, title, key in zip(st.columns(2, gap="large"), ("Accuracy", "Macro F1"),
                               ("accuracy", "macro_f1")):
        with col:
            st.subheader(title, anchor=False)
            charts.show(charts.model_comparison(
                groups, {m: [scores[m, d][key] for d in results.DATASETS]
                         for m in results.MODELS},
                percent=key == "accuracy"), key=f"cmp_{key}")
    table(
        ["Test set", "Images", "v2 accuracy", "v1 accuracy", "v2 macro F1", "v1 macro F1"],
        [[g, f"{scores['v2', d]['images']:,}",
          *(f"{scores[m, d]['accuracy']:.2%}" for m in results.MODELS),
          *(f"{scores[m, d]['macro_f1']:.4f}" for m in results.MODELS)]
         for g, d in zip(groups, results.DATASETS)],
        numeric={1, 2, 3, 4, 5},
    )

    # ── Left/right signs ──────────────────────────────────────────────────────
    section("Left and right signs",
            "Recall is the share of each sign's images that were recognised. Mirrored counts the "
            "images predicted as the same sign pointing the other way. Red means v2 is worse than v1.")
    for tab, dataset in zip(st.tabs(groups), results.DATASETS):
        with tab:
            df = results.left_right(dataset)
            if df is None:
                empty_state("No confusion matrix", "Run training/evaluate.py first.")
                continue
            rows, worse = [], set()
            for i, r in enumerate(df.itertuples()):
                rows.append([r.sign, r.images, f"{r.v2_recall:.1%}", f"{r.v1_recall:.1%}",
                             r.v2_mirrored, r.v1_mirrored])
                if r.v2_recall < r.v1_recall:
                    worse.add((i, 2))
                if r.v2_mirrored > r.v1_mirrored:
                    worse.add((i, 4))
            table(["Sign", "Images", "v2 recall", "v1 recall", "v2 mirrored", "v1 mirrored"],
                  rows, numeric={1, 2, 3, 4, 5}, worse=worse)
            st.html(f'<p class="note">Mirrored predictions in total: {df.v2_mirrored.sum()} for v2 '
                    f"and {df.v1_mirrored.sum()} for v1, out of {df.images.sum():,} images.</p>")

    # ── Settings ──────────────────────────────────────────────────────────────
    section("Architecture and training",
            "Both versions use MobileNetV2 with 224 × 224 images, global average pooling, dropout "
            f"0.3, a dense layer of 256 units, dropout 0.2 and {NUM_CLASSES} softmax outputs.")
    table(["Setting", "v2", "v1"], [list(s) for s in SETTINGS])
