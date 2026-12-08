"""
Evaluate a trained model: accuracy, macro F1, per-class report, confusion matrix.

Test sets:
    internal   5,882 images held out from the GTSRB training images
    official   the official GTSRB test set (12,630 images), extracted in
               dataset/official_test/ (GT-final_test.csv + GTSRB/Final_Test/Images)

Usage:
    python training/evaluate.py --model best_model_v2.h5 --dataset internal
    python training/evaluate.py --model best_model_v2.h5 --dataset official
"""

import argparse
import csv
import json
import logging
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

import tensorflow as tf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.core.config import DATASET_DIR, IMG_SIZE, MODELS_DIR, RESULTS_DIR
from training.augmentation import make_dataset

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)

OFFICIAL_DIR = DATASET_DIR / "official_test"


def load_labels() -> dict:
    raw = json.loads((MODELS_DIR / "labels.json").read_text())
    return {int(k): v for k, v in raw.items()}


def load_internal() -> tuple[np.ndarray, np.ndarray]:
    base = DATASET_DIR / "test"
    return (np.load(base / "test_images.npy", mmap_mode="r"),
            np.load(base / "test_labels.npy"))


def load_official() -> tuple[np.ndarray, np.ndarray]:
    """Full images resized like the training data (no ROI crop), cached as .npy."""
    with open(OFFICIAL_DIR / "GT-final_test.csv", newline="") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    y = np.array([int(r["ClassId"]) for r in rows], dtype=np.int32)

    cache = OFFICIAL_DIR / "official_images.npy"
    if not cache.exists():
        log.info(f"Preparing {len(rows)} official test images …")
        tmp = cache.with_suffix(".tmp")
        X = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8,
                                      shape=(len(rows), *IMG_SIZE, 3))
        for i, r in enumerate(rows):
            path = OFFICIAL_DIR / "GTSRB" / "Final_Test" / "Images" / r["Filename"]
            img = cv2.imread(str(path))
            if img is None:
                raise FileNotFoundError(f"Cannot read {path}")
            X[i] = cv2.resize(img, IMG_SIZE)
        X.flush()
        del X
        tmp.rename(cache)
    return np.load(cache, mmap_mode="r"), y


def evaluate(model_name: str, dataset: str) -> dict:
    model = tf.keras.models.load_model(str(MODELS_DIR / model_name), compile=False)
    X, y = load_official() if dataset == "official" else load_internal()
    labels = load_labels()
    names = [labels[i] for i in range(len(labels))]
    log.info(f"{model_name} on {dataset} test set: {len(X)} images")

    probs = model.predict(make_dataset(X, y, 32, shuffle=False), verbose=2)
    y_pred = np.argmax(probs, axis=1)

    ids = list(range(len(names)))
    kw = dict(labels=ids, target_names=names, zero_division=0)
    text = classification_report(y, y_pred, digits=4, **kw)
    per_class = classification_report(y, y_pred, output_dict=True, **kw)
    log.info("\n" + text)

    # best_model.h5 → "", best_model_v2.h5 → "_v2"
    suffix = Path(model_name).stem.replace("best_model", "")
    suffix += "_official" if dataset == "official" else ""
    reports = RESULTS_DIR / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / f"classification_report{suffix}.txt").write_text(text, encoding="utf-8")

    metrics = {
        "model":    model_name,
        "dataset":  dataset,
        "images":   int(len(y)),
        "correct":  int((y_pred == y).sum()),
        "accuracy": round(float((y_pred == y).mean()), 4),
        "macro_f1": round(per_class["macro avg"]["f1-score"], 4),
        "per_class": {n: {k: round(v, 4) for k, v in per_class[n].items()}
                      for n in names},
    }
    (reports / f"metrics{suffix}.json").write_text(json.dumps(metrics, indent=2))

    cm = confusion_matrix(y, y_pred, labels=ids)
    np.savetxt(reports / f"confusion_matrix{suffix}.csv", cm, fmt="%d", delimiter=",")
    _plot_confusion_matrix(cm, RESULTS_DIR / "plots" / f"confusion_matrix{suffix}.png",
                           f"{model_name} · {dataset} test set")
    log.info(f"accuracy {metrics['accuracy']}  macro F1 {metrics['macro_f1']}")
    return metrics


def _plot_confusion_matrix(cm: np.ndarray, path: Path, title: str):
    fig, ax = plt.subplots(figsize=(16, 16))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#0e1117")
    sns.heatmap(cm, cmap="Blues", ax=ax, linewidths=0.3, linecolor="#222",
                cbar_kws={"shrink": 0.8})
    ax.set_title(f"Confusion Matrix: {title}", color="white", fontsize=16, pad=12)
    ax.set_xlabel("Predicted class id", color="#aaa", fontsize=11)
    ax.set_ylabel("True class id", color="#aaa", fontsize=11)
    ax.tick_params(colors="#aaa", labelsize=8)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="best_model_v2.h5")
    p.add_argument("--dataset", choices=["internal", "official"], default="internal")
    a = p.parse_args()
    evaluate(a.model, a.dataset)
