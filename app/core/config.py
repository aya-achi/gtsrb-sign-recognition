"""
Core configuration for GTSRB Sign Recognition.
"""

import os
from pathlib import Path

# ── Base paths ──────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent.parent
MODELS_DIR = BASE_DIR / "models"
DATASET_DIR = BASE_DIR / "dataset"
RESULTS_DIR = BASE_DIR / "results"
STATIC_DIR = BASE_DIR / "static"

# ── Model settings ───────────────────────────────────────────────────────────
# v2 by default. To use v1, set the environment variable SIGN_MODEL=best_model.h5
MODEL_PATH = MODELS_DIR / os.environ.get("SIGN_MODEL", "best_model_v2.h5")
# Suffix of this model's files in results/: "" for v1, "_v2" for v2
MODEL_SUFFIX = MODEL_PATH.stem.replace("best_model", "")
LABELS_PATH = MODELS_DIR / "labels.json"
IMG_SIZE = (224, 224)
IMG_CHANNELS = 3
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 0.001

# ── Dataset settings ─────────────────────────────────────────────────────────
TRAIN_SPLIT = 0.70
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15
MIN_SAMPLES_PER_CLASS = 30

# ── Detection settings ────────────────────────────────────────────────────────
CONFIDENCE_THRESHOLD = 0.60
NMS_IOU_THRESHOLD = 0.45
MAX_DETECTIONS = 10

# ── App settings ──────────────────────────────────────────────────────────────
APP_NAME = "GTSRB Sign Recognition"
APP_VERSION = "1.0.0"
APP_AUTHOR = "Aya Achi, Anass Ait Lahcen"
HISTORY_FILE = RESULTS_DIR / "predictions" / "history.json"

# ── GTSRB class labels ────────────────────────────────────────────
CLASS_LABELS = {
    0:  "Speed Limit 20",
    1:  "Speed Limit 30",
    2:  "Speed Limit 50",
    3:  "Speed Limit 60",
    4:  "Speed Limit 70",
    5:  "Speed Limit 80",
    6:  "End of Speed Limit 80",
    7:  "Speed Limit 100",
    8:  "Speed Limit 120",
    9:  "No Passing",
    10: "No Passing (Trucks)",
    11: "Right of Way",
    12: "Priority Road",
    13: "Yield",
    14: "Stop",
    15: "No Vehicles",
    16: "No Trucks",
    17: "No Entry",
    18: "General Warning",
    19: "Curve Left",
    20: "Curve Right",
    21: "Double Curve",
    22: "Bumpy Road",
    23: "Slippery Road",
    24: "Road Narrows Right",
    25: "Road Work",
    26: "Traffic Signals",
    27: "Pedestrian Crossing",
    28: "Children Crossing",
    29: "Bicycles Crossing",
    30: "Ice / Snow",
    31: "Wild Animals",
    32: "End of Restrictions",
    33: "Turn Right",
    34: "Turn Left",
    35: "Ahead Only",
    36: "Straight or Right",
    37: "Straight or Left",
    38: "Keep Right",
    39: "Keep Left",
    40: "Roundabout",
    41: "End of No Passing",
    42: "End of No Passing (Trucks)",
}

NUM_CLASSES = len(CLASS_LABELS)

# ── Color palette for bounding boxes ─────────────────────────────────────────
BBOX_COLORS = {
    "high":   (0, 255, 128),    # green  – confidence ≥ 0.85
    "medium": (0, 200, 255),    # cyan   – confidence ≥ 0.60
    "low":    (0, 100, 255),    # orange – confidence < 0.60
}
