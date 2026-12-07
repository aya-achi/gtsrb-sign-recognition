"""
Evaluation script: confusion matrix + classification report.

Usage:
    python training/evaluate.py
"""

import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

import tensorflow as tf

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from app.core.config import DATASET_DIR, MODELS_DIR, RESULTS_DIR
from training.augmentation import make_dataset

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)


def load_labels() -> dict:
    path = MODELS_DIR / "labels.json"
    if path.exists():
        return {int(k): v for k, v in json.loads(path.read_text()).items()}
    return {}


def evaluate():
    log.info("Loading model …")
    model_path = MODELS_DIR / "best_model.h5"
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}. Train first.")
    model = tf.keras.models.load_model(str(model_path))

    log.info("Loading test data …")
    X_test = np.load(DATASET_DIR / "test" / "test_images.npy")
    y_test = np.load(DATASET_DIR / "test" / "test_labels.npy")
    labels = load_labels()

    log.info(f"Test set: {len(X_test)} samples")

    # Predictions
    test_ds = make_dataset(X_test, y_test, batch_size=64, shuffle=False)
    probs = model.predict(test_ds, verbose=1)
    y_pred = np.argmax(probs, axis=1)

    # Classification report
    target_names = [labels.get(i, str(i)) for i in range(len(labels))]
    report = classification_report(y_test, y_pred, target_names=target_names)
    log.info("\nClassification Report:\n" + report)

    report_path = RESULTS_DIR / "reports" / "classification_report.txt"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    log.info(f"Report saved → {report_path}")

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    _plot_confusion_matrix(cm, target_names)


def _plot_confusion_matrix(cm: np.ndarray, labels: list):
    n = len(labels)
    figsize = max(12, n * 0.5)
    fig, ax = plt.subplots(figsize=(figsize, figsize))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#0e1117")

    sns.heatmap(
        cm,
        annot=(n <= 30),
        fmt="d",
        cmap="Blues",
        xticklabels=(labels if n <= 30 else False),
        yticklabels=(labels if n <= 30 else False),
        ax=ax,
        linewidths=0.3,
        linecolor="#222",
        cbar_kws={"shrink": 0.8},
    )
    ax.set_title("Confusion Matrix", color="white", fontsize=16, pad=12)
    ax.set_xlabel("Predicted", color="#aaa", fontsize=11)
    ax.set_ylabel("True", color="#aaa", fontsize=11)
    ax.tick_params(colors="#aaa", labelsize=7 if n > 20 else 9)

    plt.tight_layout()
    path = RESULTS_DIR / "plots" / "confusion_matrix.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    log.info(f"Confusion matrix saved → {path}")


if __name__ == "__main__":
    evaluate()
