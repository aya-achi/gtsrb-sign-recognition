"""
Dataset preprocessing pipeline for GTSRB Sign Recognition.

Supports:
  - GTSRB structure  (class folders)
  - Flat directory   (class_id_*.png naming)
  - CSV manifest

Usage:
    python training/preprocess.py --src dataset/raw --dst dataset
"""

import argparse
import csv
import json
import logging
import os
import shutil
from pathlib import Path

import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from tqdm import tqdm

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from app.core.config import (
    DATASET_DIR, IMG_SIZE,
    TRAIN_SPLIT, VAL_SPLIT, TEST_SPLIT,
    CLASS_LABELS, MIN_SAMPLES_PER_CLASS,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_gtsrb(root: Path) -> tuple[list, list]:
    """Load GTSRB-style folder structure (subdir name = class id)."""
    images, labels = [], []
    for cls_dir in sorted(root.iterdir()):
        if not cls_dir.is_dir():
            continue
        try:
            cls_id = int(cls_dir.name)
        except ValueError:
            continue
        for img_path in cls_dir.glob("**/*.png"):
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            img = cv2.resize(img, IMG_SIZE)
            images.append(img)
            labels.append(cls_id)
    return images, labels


def load_flat(root: Path) -> tuple[list, list]:
    """
    Load flat directory where filenames start with class id:
        00000_00001_00027.png  → class 0
    """
    images, labels = [], []
    for img_path in sorted(root.glob("*.png")):
        try:
            cls_id = int(img_path.stem.split("_")[0])
        except ValueError:
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        img = cv2.resize(img, IMG_SIZE)
        images.append(img)
        labels.append(cls_id)
    return images, labels


def to_array(images: list) -> np.ndarray:
    """Stack as uint8; scaling happens in training/augmentation.py."""
    return np.array(images, dtype=np.uint8)


def save_split(X: np.ndarray, y: np.ndarray,
               dst: Path, split: str):
    """Save numpy arrays for a given split."""
    dst.mkdir(parents=True, exist_ok=True)
    np.save(dst / f"{split}_images.npy", X)
    np.save(dst / f"{split}_labels.npy", y)
    log.info(f"  {split}: {len(X)} samples → {dst}")


# ── Main pipeline ─────────────────────────────────────────────────────────────

def preprocess_dataset(src: Path, dst: Path = DATASET_DIR):
    log.info(f"Loading dataset from {src} …")

    # Try GTSRB layout first; fall back to flat
    if any(p.is_dir() for p in src.iterdir()):
        images, labels = load_gtsrb(src)
    else:
        images, labels = load_flat(src)

    if not images:
        raise RuntimeError("No images found. Check the source directory.")

    log.info(f"Loaded {len(images)} images across "
             f"{len(set(labels))} classes.")

    # Filter classes with too few samples
    from collections import Counter
    counts = Counter(labels)
    valid_cls = {c for c, n in counts.items() if n >= MIN_SAMPLES_PER_CLASS}
    filtered = [(img, lbl) for img, lbl in zip(images, labels)
                if lbl in valid_cls]
    images, labels = zip(*filtered)
    log.info(f"After filtering: {len(images)} images, "
             f"{len(valid_cls)} classes retained.")

    # Remap labels to contiguous ids
    cls_sorted = sorted(valid_cls)
    remap = {old: new for new, old in enumerate(cls_sorted)}
    labels = [remap[l] for l in labels]

    # Save label mapping
    label_map = {new: CLASS_LABELS.get(old, str(old))
                 for old, new in remap.items()}
    lbl_path = dst / "labels.json"
    lbl_path.parent.mkdir(parents=True, exist_ok=True)
    lbl_path.write_text(json.dumps(label_map, indent=2))
    log.info(f"Labels saved → {lbl_path}")

    X = to_array(list(images))
    y = np.array(labels, dtype=np.int32)

    # Split
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=(1 - TRAIN_SPLIT), random_state=42, stratify=y
    )
    rel_val = VAL_SPLIT / (VAL_SPLIT + TEST_SPLIT)
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=(1 - rel_val), random_state=42, stratify=y_tmp
    )

    save_split(X_train, y_train, dst / "train",      "train")
    save_split(X_val,   y_val,   dst / "validation", "validation")
    save_split(X_test,  y_test,  dst / "test",       "test")

    log.info("✓ Preprocessing complete.")
    return len(cls_sorted)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path, required=True,
                        help="Raw dataset root directory")
    parser.add_argument("--dst", type=Path, default=DATASET_DIR)
    args = parser.parse_args()
    preprocess_dataset(args.src, args.dst)
