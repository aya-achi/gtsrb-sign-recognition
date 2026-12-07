"""
Inference service – loads the trained model and runs predictions.
"""

import json
import time
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from app.core.config import (
    MODEL_PATH, LABELS_PATH, IMG_SIZE, CLASS_LABELS,
    CONFIDENCE_THRESHOLD, BBOX_COLORS,
)

logger = logging.getLogger(__name__)


class TrafficSignPredictor:
    """Singleton predictor wrapping the Keras model."""

    _instance: Optional["TrafficSignPredictor"] = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._loaded = False
        return cls._instance

    # ── Initialisation ────────────────────────────────────────────────────────
    def load(self):
        """Load model and labels from disk."""
        if self._loaded:
            return
        try:
            if not MODEL_PATH.exists():
                raise FileNotFoundError(
                    f"Model not found at {MODEL_PATH}. "
                    "Train first: python training/train.py"
                )
            logger.info(f"Loading model from {MODEL_PATH} …")
            self.model = tf.keras.models.load_model(str(MODEL_PATH))

            if LABELS_PATH.exists():
                with open(LABELS_PATH) as f:
                    raw = json.load(f)
                self.labels = {int(k): v for k, v in raw.items()}
            else:
                self.labels = CLASS_LABELS

            self._loaded = True
            logger.info("Model loaded successfully ✓")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    # ── Preprocessing ─────────────────────────────────────────────────────────
    @staticmethod
    def preprocess(image: np.ndarray) -> np.ndarray:
        """
        Resize and apply MobileNetV2 preprocessing for a single frame.

        Args:
            image: BGR (OpenCV) or greyscale uint8 array

        Returns:
            float32 RGB array of shape (1, H, W, 3) with values in [-1, 1]
        """
        img = cv2.resize(image, IMG_SIZE)
        if len(img.shape) == 2:                      # greyscale → RGB
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        else:                                        # OpenCV BGR → RGB
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = preprocess_input(img.astype(np.float32))
        return np.expand_dims(img, axis=0)

    # ── Single image prediction ───────────────────────────────────────────────
    def predict(self, image: np.ndarray) -> dict:
        """
        Predict the traffic sign class from an image array.

        Returns:
            {
                "class_id": int,
                "label":    str,
                "confidence": float,      # 0 – 1
                "all_probs": list[float], # softmax vector
                "inference_ms": float,
            }
        """
        self.load()
        t0 = time.perf_counter()
        inp = self.preprocess(image)
        probs = self.model.predict(inp, verbose=0)[0]
        ms = (time.perf_counter() - t0) * 1000

        class_id = int(np.argmax(probs))
        confidence = float(probs[class_id])
        label = self.labels.get(class_id, f"Class {class_id}")

        return {
            "class_id":    class_id,
            "label":       label,
            "confidence":  confidence,
            "all_probs":   probs.tolist(),
            "inference_ms": round(ms, 2),
        }

    # ── Batch prediction ──────────────────────────────────────────────────────
    def predict_batch(self, images: list[np.ndarray]) -> list[dict]:
        """Run predictions on a list of cropped ROIs."""
        self.load()
        if not images:
            return []
        batch = np.vstack([self.preprocess(img) for img in images])
        t0 = time.perf_counter()
        probs_all = self.model.predict(batch, verbose=0)
        ms = (time.perf_counter() - t0) * 1000

        results = []
        for i, probs in enumerate(probs_all):
            class_id = int(np.argmax(probs))
            results.append({
                "class_id":    class_id,
                "label":       self.labels.get(class_id, f"Class {class_id}"),
                "confidence":  float(probs[class_id]),
                "all_probs":   probs.tolist(),
                "inference_ms": round(ms / len(images), 2),
            })
        return results

    # ── Overlay utilities ─────────────────────────────────────────────────────
    @staticmethod
    def draw_prediction_overlay(frame: np.ndarray,
                                label: str,
                                confidence: float,
                                bbox: Optional[tuple] = None) -> np.ndarray:
        """
        Draw label + confidence overlay on a frame.

        Args:
            frame:      BGR image
            label:      predicted class name
            confidence: 0 – 1
            bbox:       (x, y, w, h) or None  →  full-frame border

        Returns:
            annotated BGR image
        """
        out = frame.copy()
        h, w = out.shape[:2]

        # Choose colour based on confidence
        if confidence >= 0.85:
            color = BBOX_COLORS["high"]
        elif confidence >= CONFIDENCE_THRESHOLD:
            color = BBOX_COLORS["medium"]
        else:
            color = BBOX_COLORS["low"]

        # Draw bounding box
        if bbox:
            x, y, bw, bh = bbox
            cv2.rectangle(out, (x, y), (x + bw, y + bh), color, 2)
            tx, ty = x, max(y - 10, 15)
        else:
            cv2.rectangle(out, (5, 5), (w - 5, h - 5), color, 2)
            tx, ty = 10, 30

        # Draw label background pill
        text = f"{label}  {confidence * 100:.1f}%"
        (tw, th), bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(out, (tx, ty - th - bl - 4),
                      (tx + tw + 8, ty + 4), color, cv2.FILLED)
        cv2.putText(out, text, (tx + 4, ty), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 0, 0), 2, cv2.LINE_AA)

        return out
