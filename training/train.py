"""
Two-stage training for GTSRB Sign Recognition.

Stage "head":     train the classifier head, MobileNetV2 base frozen.
Stage "finetune": also train the top layers of the base at a low learning rate.

The best model on validation accuracy is saved to --output. The test set is
never used here: run training/evaluate.py afterwards.

Usage:
    python training/train.py [--output best_model_v2.h5]
    python training/train.py --start finetune    # resume after the head stage
"""

import argparse
import csv
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import tensorflow as tf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.core.config import (
    DATASET_DIR, MODELS_DIR, RESULTS_DIR, BATCH_SIZE, LEARNING_RATE, NUM_CLASSES,
)
from app.models.cnn_model import (
    build_cnn_model, get_callbacks, unfreeze_top_layers,
)
from training.augmentation import make_dataset

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)s | %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

PROTECTED = "best_model.h5"     # v1, never overwritten


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_split(name: str, subset: int | None = None):
    """Memory-mapped images + labels; `subset` keeps a random sample."""
    base = DATASET_DIR / name
    X = np.load(base / f"{name}_images.npy", mmap_mode="r")
    y = np.load(base / f"{name}_labels.npy")
    if subset and subset < len(X):
        idx = np.sort(np.random.default_rng(42).choice(len(X), subset, replace=False))
        X, y = np.array(X[idx]), y[idx]
    return X, y


def get_class_weights(y: np.ndarray) -> dict:
    """Square-root-softened inverse frequency, averaging 1 over the samples."""
    counts = np.bincount(y, minlength=NUM_CLASSES)
    w = 1.0 / np.sqrt(np.maximum(counts, 1))
    w *= counts.sum() / (w * counts).sum()
    return {i: float(v) for i, v in enumerate(w)}


def read_log(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]


def plot_history(head: list[dict], fine: list[dict], path: Path):
    """Save accuracy and loss curves for both stages."""
    rows = head + fine
    epochs = range(1, len(rows) + 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor("#0e1117")
    for ax, key, title, colors in (
        (axes[0], "accuracy", "Model Accuracy", ("#00ff88", "#00aaff")),
        (axes[1], "loss", "Model Loss", ("#ff6b6b", "#ffd93d")),
    ):
        ax.set_facecolor("#1a1d27")
        ax.plot(epochs, [r[key] for r in rows], colors[0], lw=2, label="Train")
        ax.plot(epochs, [r[f"val_{key}"] for r in rows], colors[1], lw=2,
                ls="--", label="Validation")
        if head and fine:
            ax.axvline(len(head) + 0.5, color="#888", ls=":", label="Fine-tuning starts")
        ax.set_title(title, color="white", fontsize=14, pad=10)
        ax.set_xlabel("Epoch", color="#aaa")
        ax.tick_params(colors="#aaa")
        ax.legend(facecolor="#1a1d27", edgecolor="#333", labelcolor="white")
        ax.grid(alpha=0.2, color="#444")
    plt.tight_layout(pad=2)
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    log.info(f"Training curves saved → {path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def train(output: str = "best_model_v2.h5",
          start: str = "head",
          head_epochs: int = 8,
          fine_epochs: int = 14,
          unfreeze: int = 50,
          batch_size: int = BATCH_SIZE,
          head_lr: float = LEARNING_RATE,
          fine_lr: float = 1e-5,
          subset: int | None = None):

    if Path(output).name == PROTECTED:
        raise ValueError(f"{PROTECTED} is the v1 model and must not be overwritten.")

    tf.keras.utils.set_random_seed(42)
    tag = Path(output).stem
    checkpoint = MODELS_DIR / output
    log_dir = RESULTS_DIR / "logs" / tag
    log_dir.mkdir(parents=True, exist_ok=True)

    X_train, y_train = load_split("train", subset)
    X_val, y_val = load_split("validation", subset and subset // 4)
    log.info(f"Train: {len(X_train)}  Val: {len(X_val)}")
    weights = get_class_weights(y_train)
    log.info(f"Class weights: {min(weights.values()):.2f} – {max(weights.values()):.2f}")

    train_ds = make_dataset(X_train, y_train, batch_size, augment=True)
    val_ds = make_dataset(X_val, y_val, batch_size, shuffle=False)

    head_log, fine_log = log_dir / "head.csv", log_dir / "finetune.csv"

    # Stage A: classifier head
    if start == "head":
        log.info(f"Stage A: head only, up to {head_epochs} epochs, lr {head_lr}")
        model = build_cnn_model(learning_rate=head_lr)
        model.fit(train_ds, validation_data=val_ds, epochs=head_epochs,
                  class_weight=weights, verbose=2,
                  callbacks=get_callbacks(str(checkpoint), str(log_dir), "head",
                                          patience_es=3))

    # Stage B: fine-tune from the best head-stage model
    model = tf.keras.models.load_model(str(checkpoint), compile=False)
    n = unfreeze_top_layers(model, unfreeze, fine_lr)
    best = max((r["val_accuracy"] for r in read_log(head_log) + read_log(fine_log)),
               default=None)
    log.info(f"Stage B: top {unfreeze} base layers ({n} with trainable weights), "
             f"up to {fine_epochs} epochs, lr {fine_lr}, val accuracy to beat: {best}")
    model.fit(train_ds, validation_data=val_ds, epochs=fine_epochs,
              class_weight=weights, verbose=2,
              callbacks=get_callbacks(str(checkpoint), str(log_dir), "finetune",
                                      best_so_far=best))

    # Artefacts
    head, fine = read_log(head_log), read_log(fine_log)
    suffix = tag.replace("best_model", "")
    plot_history(head, fine, RESULTS_DIR / "plots" / f"training_curves{suffix}.png")
    report = {
        "head_epochs":       len(head),
        "finetune_epochs":   len(fine),
        "best_val_acc_head": round(max(r["val_accuracy"] for r in head), 4),
        "best_val_acc":      round(max(r["val_accuracy"] for r in head + fine), 4),
    }
    path = RESULTS_DIR / "reports" / f"training_report{suffix}.json"
    path.write_text(json.dumps(report, indent=2))
    log.info(f"Training complete: {report}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="best_model_v2.h5")
    p.add_argument("--start", choices=["head", "finetune"], default="head")
    p.add_argument("--head-epochs", type=int, default=8)
    p.add_argument("--fine-epochs", type=int, default=14)
    p.add_argument("--unfreeze", type=int, default=50)
    p.add_argument("--batch", type=int, default=BATCH_SIZE)
    p.add_argument("--subset", type=int, default=None,
                   help="train on N images only (quick test)")
    a = p.parse_args()
    train(a.output, a.start, a.head_epochs, a.fine_epochs, a.unfreeze, a.batch,
          subset=a.subset)
