"""
Shared image-processing helpers.
"""

import io
import base64
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image


def pil_to_cv2(pil_img: Image.Image) -> np.ndarray:
    """Convert PIL image → BGR OpenCV array."""
    arr = np.array(pil_img.convert("RGB"))
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def cv2_to_pil(cv2_img: np.ndarray) -> Image.Image:
    """Convert BGR OpenCV array → PIL image."""
    rgb = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def encode_image_base64(img: np.ndarray) -> str:
    """Encode BGR image as base64 PNG string for display."""
    _, buf = cv2.imencode(".png", img)
    return base64.b64encode(buf.tobytes()).decode("utf-8")


def draw_fps(frame: np.ndarray, fps: float) -> np.ndarray:
    """Stamp FPS counter onto a frame."""
    text = f"FPS: {fps:.1f}"
    cv2.putText(frame, text, (10, frame.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 128), 2, cv2.LINE_AA)
    return frame


def sliding_window(image: np.ndarray,
                   step: int = 32,
                   win_size: tuple = (64, 64)):
    """
    Generator that yields (x, y, window) tuples via sliding window.
    Used for crude detection in the absence of a region-proposal network.
    """
    for y in range(0, image.shape[0] - win_size[1], step):
        for x in range(0, image.shape[1] - win_size[0], step):
            yield x, y, image[y:y + win_size[1], x:x + win_size[0]]


def non_max_suppression(boxes: list, scores: list,
                        iou_threshold: float = 0.45) -> list:
    """
    Simple NMS implementation.

    Args:
        boxes:         list of [x, y, w, h]
        scores:        confidence scores
        iou_threshold: IoU cutoff

    Returns:
        Filtered list of (box, score) tuples.
    """
    if not boxes:
        return []

    x1 = np.array([b[0] for b in boxes], dtype=float)
    y1 = np.array([b[1] for b in boxes], dtype=float)
    x2 = x1 + np.array([b[2] for b in boxes], dtype=float)
    y2 = y1 + np.array([b[3] for b in boxes], dtype=float)
    sc = np.array(scores, dtype=float)

    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = sc.argsort()[::-1]

    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1 + 1) * np.maximum(0, yy2 - yy1 + 1)
        iou = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[np.where(iou <= iou_threshold)[0] + 1]

    return [(boxes[i], scores[i]) for i in keep]
