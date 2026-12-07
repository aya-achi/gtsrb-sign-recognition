"""
Training entry point for GTSRB Sign Recognition.

Usage:
    python training/train.py [--epochs 50] [--batch 32] [--lr 0.001]
"""

import argparse
import json
import logging
import os
import sys
import shutil
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import tensorflow as tf

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from app.core.config import (
    DATASET_DIR, MODELS_DIR, RESULTS_DIR,
    IMG_SIZE, BATCH_SIZE, EPOCHS, LEARNING_RATE, NUM_CLASSES,
)
from app.models.cnn_model import build_cnn_model, get_callbacks
from training.augmentation import make_dataset

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)s | %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_split(name: str) -> tuple[np.ndarray, np.ndarray]:
    base = DATASET_DIR / name
    X = np.load(base / f"{name}_images.npy")
    y = np.load(base / f"{name}_labels.npy")
    return X, y


def plot_history(history, out_dir: Path):
    """Save accuracy and loss curves."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor("#0e1117")
    for ax in axes:
        ax.set_facecolor("#1a1d27")
        for spine in ax.spines.values():
            spine.set_edgecolor("#333")

    acc = history.history["accuracy"]
    val_acc = history.history["val_accuracy"]
    loss = history.history["loss"]
    val_loss = history.history["val_loss"]
    epochs_r = range(1, len(acc) + 1)

    # Accuracy
    axes[0].plot(epochs_r, acc, "#00ff88", linewidth=2, label="Train")
    axes[0].plot(epochs_r, val_acc, "#00aaff", linewidth=2,
                 linestyle="--", label="Validation")
    axes[0].set_title("Model Accuracy", color="white", fontsize=14, pad=10)
    axes[0].set_xlabel("Epoch", color="#aaa")
    axes[0].set_ylabel("Accuracy", color="#aaa")
    axes[0].tick_params(colors="#aaa")
    axes[0].legend(facecolor="#1a1d27", edgecolor="#333",
                   labelcolor="white")
    axes[0].grid(alpha=0.2, color="#444")

    # Loss
    axes[1].plot(epochs_r, loss, "#ff6b6b", linewidth=2, label="Train")
    axes[1].plot(epochs_r, val_loss, "#ffd93d", linewidth=2,
                 linestyle="--", label="Validation")
    axes[1].set_title("Model Loss", color="white", fontsize=14, pad=10)
    axes[1].set_xlabel("Epoch", color="#aaa")
    axes[1].set_ylabel("Loss", color="#aaa")
    axes[1].tick_params(colors="#aaa")
    axes[1].legend(facecolor="#1a1d27", edgecolor="#333",
                   labelcolor="white")
    axes[1].grid(alpha=0.2, color="#444")

    plt.tight_layout(pad=2)
    path = out_dir / "training_curves.png"
    plt.savefig(path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    log.info(f"Training curves saved → {path}")


def save_training_report(history, test_acc: float, out_dir: Path):
    report = {
        "final_train_acc":  round(history.history["accuracy"][-1], 4),
        "final_val_acc":    round(history.history["val_accuracy"][-1], 4),
        "best_val_acc":     round(max(history.history["val_accuracy"]), 4),
        "test_accuracy":    round(test_acc, 4),
        "epochs_trained":   len(history.history["accuracy"]),
    }
    path = out_dir / "reports" / "training_report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2))
    log.info(f"Training report saved → {path}")
    return report


# ── Main ──────────────────────────────────────────────────────────────────────

def train(epochs: int = EPOCHS,
          batch_size: int = BATCH_SIZE,
          lr: float = LEARNING_RATE):

    log.info("═" * 60)
    log.info("  GTSRB Sign Recognition – Training")
    log.info("═" * 60)

    # GPU setup
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        log.info(f"GPU detected: {gpus}")
        tf.config.experimental.set_memory_growth(gpus[0], True)
    else:
        log.info("No GPU found – using CPU.")

    # Load data
    log.info("Loading datasets …")
    X_train, y_train = load_split("train")
    X_val,   y_val   = load_split("validation")
    X_test,  y_test  = load_split("test")
    log.info(f"  Train: {len(X_train)}  Val: {len(X_val)}  Test: {len(X_test)}")

    num_classes = len(set(y_train.tolist()))
    log.info(f"  Classes: {num_classes}")

    # Build datasets
    train_ds = make_dataset(X_train, y_train, batch_size, augment=True,  shuffle=True)
    val_ds   = make_dataset(X_val,   y_val,   batch_size, augment=False, shuffle=False)
    test_ds  = make_dataset(X_test,  y_test,  batch_size, augment=False, shuffle=False)

    # Build model
    model = build_cnn_model(num_classes=num_classes, learning_rate=lr)
    model.summary(line_length=80)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint_path = str(MODELS_DIR / "best_model.h5")
    callbacks = get_callbacks(checkpoint_path)

    # Train
    log.info(f"\nStarting training for {epochs} epochs …")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1,
    )

    # Evaluate on test set
    log.info("\nEvaluating on test set …")
    test_loss, test_acc = model.evaluate(test_ds, verbose=0)
    log.info(f"  Test accuracy : {test_acc * 100:.2f}%")
    log.info(f"  Test loss     : {test_loss:.4f}")

    # Copy labels.json into models/
    src_lbl = DATASET_DIR / "labels.json"
    dst_lbl = MODELS_DIR / "labels.json"
    if src_lbl.exists():
        shutil.copy(src_lbl, dst_lbl)
        log.info(f"Labels copied → {dst_lbl}")

    # Save artefacts
    plot_history(history, RESULTS_DIR / "plots")
    report = save_training_report(history, test_acc, RESULTS_DIR)

    log.info("\n✓ Training complete.")
    log.info(f"  Best model  : {checkpoint_path}")
    log.info(f"  Test accuracy: {report['test_accuracy'] * 100:.2f}%")
    return history, test_acc


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch",  type=int, default=BATCH_SIZE)
    parser.add_argument("--lr",     type=float, default=LEARNING_RATE)
    args = parser.parse_args()
    train(args.epochs, args.batch, args.lr)
