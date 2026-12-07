"""
Prediction history service – persists results to a JSON file.
"""

import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from app.core.config import HISTORY_FILE


class PredictionHistory:
    """Append-only prediction log stored as JSON."""

    def __init__(self, filepath: Path = HISTORY_FILE):
        self.filepath = filepath
        self.filepath.parent.mkdir(parents=True, exist_ok=True)
        if not self.filepath.exists():
            self.filepath.write_text("[]")

    # ── Internal helpers ─────────────────────────────────────────────────────
    def _load(self) -> list:
        try:
            return json.loads(self.filepath.read_text())
        except Exception:
            return []

    def _save(self, records: list):
        self.filepath.write_text(json.dumps(records, indent=2))

    # ── Public API ────────────────────────────────────────────────────────────
    def add(self, prediction: dict, source: str = "image") -> dict:
        """
        Append a prediction record.

        Args:
            prediction: output from TrafficSignPredictor.predict()
            source:     "image" | "video" | "webcam"

        Returns:
            The stored record (with id and timestamp).
        """
        records = self._load()
        record = {
            "id":          str(uuid.uuid4())[:8],
            "timestamp":   datetime.now().isoformat(timespec="seconds"),
            "source":      source,
            "class_id":    prediction.get("class_id"),
            "label":       prediction.get("label"),
            "confidence":  round(prediction.get("confidence", 0) * 100, 1),
            "inference_ms": prediction.get("inference_ms"),
        }
        records.append(record)
        self._save(records)
        return record

    def get_all(self) -> list:
        return self._load()

    def clear(self):
        self._save([])

    def get_stats(self) -> dict:
        """Return aggregate statistics for the analytics dashboard."""
        records = self._load()
        if not records:
            return {}

        confidences = [r["confidence"] for r in records]
        labels = [r["label"] for r in records]
        sources = [r["source"] for r in records]

        from collections import Counter
        label_counts = Counter(labels)
        source_counts = Counter(sources)

        return {
            "total":           len(records),
            "avg_confidence":  round(sum(confidences) / len(confidences), 1),
            "max_confidence":  max(confidences),
            "min_confidence":  min(confidences),
            "top_labels":      label_counts.most_common(10),
            "source_dist":     dict(source_counts),
        }
