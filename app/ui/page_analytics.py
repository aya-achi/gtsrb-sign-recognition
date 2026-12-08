"""
Analytics page: confusion matrix, per-sign scores and training curves.
"""

import pandas as pd
import streamlit as st

from app.core.config import CLASS_LABELS, RESULTS_DIR
from app.ui import charts, results
from app.ui.components import empty_state, page_header, section, stats, table


def render():
    page_header("Analytics", "Where the model is right, where it is wrong and how it was trained.")

    c1, c2 = st.columns(2, gap="large")
    dataset = c1.selectbox("Test set", list(results.DATASETS),
                           format_func=lambda d: d if d.startswith("Official") else f"{d} (optimistic)")
    models = list(results.MODELS)
    current = results.model_name()
    model = c2.selectbox("Model", models, index=models.index(current) if current in models else 0)
    suffix = results.MODELS[model]

    m, cm = results.metrics(dataset, suffix), results.confusion(dataset, suffix)
    if m is None or cm is None:
        empty_state("No results for this choice", "Run training/evaluate.py first.")
    else:
        _show_evaluation(m, cm)
    _show_training(model, suffix)


def _show_evaluation(m: dict, cm):
    per_class = pd.DataFrame(m["per_class"]).T
    worst = per_class["f1-score"].idxmin()
    stats([
        ("Accuracy", f"{m['accuracy']:.2%}", f"{m['correct']:,} of {m['images']:,} images"),
        ("Macro F1", f"{m['macro_f1']:.3f}", "Every sign counts equally"),
        ("Weakest sign", worst, f"F1 {per_class.loc[worst, 'f1-score']:.3f}"),
    ], main_first=True)

    section("Most frequent mistakes")
    table(["True sign", "Predicted as", "Images", "Share of the sign's images"],
          [[r.true, r.pred, r.images, f"{r.share:.1%}"]
           for r in results.top_confusions(cm).itertuples()], numeric={2, 3})

    section("Confusion matrix",
            "Rows are the true signs, columns the predicted ones. A perfect model would only "
            "fill the diagonal. Hover over a cell to see the numbers.")
    errors_only = st.toggle("Show mistakes only", value=False)
    names = [CLASS_LABELS[i] for i in range(len(cm))]
    charts.show(charts.confusion_heatmap(cm, names, errors_only), key="confusion")

    section("Scores per sign", "Sorted from the weakest to the strongest F1.")
    df = per_class.sort_values("f1-score").reset_index(names="Sign")
    df = df.rename(columns={"precision": "Precision", "recall": "Recall",
                            "f1-score": "F1", "support": "Images"})
    df["Images"] = df["Images"].astype(int)
    bar = lambda: st.column_config.ProgressColumn(format="%.3f", min_value=0, max_value=1)
    st.dataframe(df, width="stretch", hide_index=True, height=420,
                 column_config={"Precision": bar(), "Recall": bar(), "F1": bar()})


def _show_training(model: str, suffix: str):
    report, history = results.training_report(suffix), results.training_history(suffix)
    note = ""
    if report:
        epochs = report.get("epochs_trained") or report["head_epochs"] + report["finetune_epochs"]
        note = (f"{model} was trained for {epochs} epochs. "
                f"Best validation accuracy: {report['best_val_acc']:.2%}.")
        if history is not None:
            note += (" Training accuracy is lower because it is measured "
                     "on augmented images, with dropout.")
    section("Training curves", note)

    if history is not None:
        for col, title, name in zip(st.columns(2, gap="large"), ("Accuracy", "Loss"),
                                    ("accuracy", "loss")):
            with col:
                st.subheader(title, anchor=False)
                charts.show(charts.training_curve(history, name, name == "accuracy"),
                            key=f"curve_{name}")
        return
    image = RESULTS_DIR / "plots" / f"training_curves{suffix}.png"
    if image.exists():
        st.image(str(image), width="stretch",
                 caption="Saved image: the values per epoch were not kept for this model.")
    else:
        empty_state("No training curves", "They are saved when training/train.py finishes.")
