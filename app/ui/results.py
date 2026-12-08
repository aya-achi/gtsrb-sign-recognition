"""
Measured results read from results/reports/. No page hardcodes a score.
"""

import json

import numpy as np
import pandas as pd

from app.core.config import CLASS_LABELS, MODEL_PATH, MODEL_SUFFIX, RESULTS_DIR

REPORTS = RESULTS_DIR / "reports"

# Display name → suffix of the files. The official test set always comes first.
MODELS = {"v2": "_v2", "v1": ""}
DATASETS = {"Official test set": "_official", "Internal split": ""}

# Every sign with a mirrored counterpart: (class id, mirrored class id)
MIRRORED = [(19, 20), (20, 19), (34, 33), (33, 34), (37, 36), (36, 37), (39, 38), (38, 39)]


def model_name() -> str:
    """Short name of the model in use: v1, v2 or the file name."""
    names = {suffix: name for name, suffix in MODELS.items()}
    return names.get(MODEL_SUFFIX, MODEL_PATH.name)


def _json(name: str) -> dict | None:
    path = REPORTS / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def metrics(dataset: str, suffix: str = MODEL_SUFFIX) -> dict | None:
    return _json(f"metrics{suffix}{DATASETS[dataset]}")


def latency(suffix: str = MODEL_SUFFIX) -> dict | None:
    return _json(f"latency{suffix}")


def training_report(suffix: str = MODEL_SUFFIX) -> dict | None:
    return _json(f"training_report{suffix}")


def training_history(suffix: str) -> pd.DataFrame | None:
    path = REPORTS / f"training_history{suffix}.csv"
    return pd.read_csv(path) if path.exists() else None


def confusion(dataset: str, suffix: str) -> np.ndarray | None:
    """Confusion matrix in images: rows are true classes, columns predictions."""
    path = REPORTS / f"confusion_matrix{suffix}{DATASETS[dataset]}.csv"
    return np.loadtxt(path, delimiter=",", dtype=int) if path.exists() else None


def left_right(dataset: str) -> pd.DataFrame | None:
    """Recall and mirrored predictions of the left/right signs, v1 and v2."""
    cms = {name: confusion(dataset, suffix) for name, suffix in MODELS.items()}
    if any(cm is None for cm in cms.values()):
        return None
    rows = []
    for true, mirror in MIRRORED:
        row = {"sign": CLASS_LABELS[true], "images": int(cms["v2"][true].sum())}
        for name, cm in cms.items():
            row[f"{name}_recall"] = cm[true, true] / cm[true].sum()
            row[f"{name}_mirrored"] = int(cm[true, mirror])
        rows.append(row)
    return pd.DataFrame(rows)


def top_confusions(cm: np.ndarray, n: int = 8) -> pd.DataFrame:
    """The n most frequent mistakes."""
    errors = cm.copy()
    np.fill_diagonal(errors, 0)
    rows = []
    for i in np.argsort(errors, axis=None)[::-1][:n]:
        true, pred = divmod(int(i), errors.shape[1])
        if errors[true, pred]:
            rows.append((CLASS_LABELS[true], CLASS_LABELS[pred], int(errors[true, pred]),
                         errors[true, pred] / cm[true].sum()))
    return pd.DataFrame(rows, columns=["true", "pred", "images", "share"])
