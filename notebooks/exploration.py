# ── GTSRB Sign Recognition – Exploration Notebook ──────────────────────────────
# Run cell by cell in Jupyter or convert with `jupytext`
# ---

# %% [markdown]
# # GTSRB Sign Recognition – Data Exploration

# %% Setup
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams["figure.facecolor"] = "#0e1117"
matplotlib.rcParams["axes.facecolor"]   = "#1a1d27"
matplotlib.rcParams["text.color"]       = "white"
matplotlib.rcParams["axes.labelcolor"]  = "#aaa"
matplotlib.rcParams["xtick.color"]      = "#aaa"
matplotlib.rcParams["ytick.color"]      = "#aaa"

from app.core.config import DATASET_DIR, CLASS_LABELS

# %% Load training data
X_train = np.load(DATASET_DIR / "train" / "train_images.npy")
y_train = np.load(DATASET_DIR / "train" / "train_labels.npy")
print(f"Train  : {X_train.shape}  labels: {y_train.shape}")

# %% Class distribution
from collections import Counter
import pandas as pd

counts = Counter(y_train.tolist())
df = pd.DataFrame({
    "Class": [CLASS_LABELS.get(k, str(k)) for k in sorted(counts)],
    "Count": [counts[k] for k in sorted(counts)],
})

fig, ax = plt.subplots(figsize=(14, 5))
ax.bar(df["Class"], df["Count"], color="#00ff88", alpha=0.8)
ax.set_xticklabels(df["Class"], rotation=60, ha="right", fontsize=8)
ax.set_title("Class Distribution", fontsize=14)
plt.tight_layout()
plt.show()

# %% Sample grid
def show_samples(X, y, n=5):
    classes = sorted(set(y.tolist()))[:n]
    fig, axes = plt.subplots(n, 5, figsize=(12, n * 2.2))
    for row, cls in enumerate(classes):
        idxs = np.where(y == cls)[0][:5]
        for col, idx in enumerate(idxs):
            ax = axes[row][col]
            ax.imshow(X[idx])
            ax.axis("off")
            if col == 0:
                ax.set_ylabel(CLASS_LABELS.get(cls, cls),
                              color="#00ff88", fontsize=8)
    plt.suptitle("Sample Images per Class", color="white", fontsize=14)
    plt.tight_layout()
    plt.show()

show_samples(X_train, y_train, n=min(8, len(set(y_train.tolist()))))
