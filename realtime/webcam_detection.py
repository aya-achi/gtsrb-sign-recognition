"""
Real-time webcam traffic sign detection using OpenCV.

Controls:
    Q / ESC  – quit
    S        – save screenshot
    P        – pause / resume
    R        – reset history
"""

import time
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from app.services.predictor import TrafficSignPredictor
from app.utils.image_utils import draw_fps, non_max_suppression
from app.core.config import (
    CONFIDENCE_THRESHOLD, RESULTS_DIR, IMG_SIZE, BBOX_COLORS,
)

log = logging.getLogger(__name__)
SCREENSHOT_DIR = RESULTS_DIR / "predictions" / "screenshots"


def detect_regions(frame: np.ndarray) -> list[tuple]:
    """
    Crude multi-scale sliding-window detector.
    Returns list of (x, y, w, h) candidate ROIs.
    """
    rois = []
    h, w = frame.shape[:2]
    for scale in [0.25, 0.35, 0.5]:
        win_h = int(h * scale)
        win_w = int(w * scale)
        step = int(min(win_h, win_w) * 0.5)
        for y in range(0, h - win_h, step):
            for x in range(0, w - win_w, step):
                rois.append((x, y, win_w, win_h))
    return rois


def run_webcam(camera_id: int = 0,
               display_width: int = 960,
               display_height: int = 540,
               use_multiscale: bool = False):
    """Main webcam loop."""
    predictor = TrafficSignPredictor()
    predictor.load()

    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera {camera_id}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  display_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, display_height)

    SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
    log.info("Webcam started. Press Q/ESC to quit, S to screenshot, P to pause.")

    paused = False
    frame_count = 0
    fps = 0.0
    t_fps = time.perf_counter()
    prediction_cache = {"label": "–", "confidence": 0.0}

    while True:
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("s"):
            _save_screenshot(frame if not paused else frame,
                             prediction_cache, SCREENSHOT_DIR)
        elif key == ord("p"):
            paused = not paused
            log.info("PAUSED" if paused else "RESUMED")
        elif key == ord("r"):
            prediction_cache = {"label": "–", "confidence": 0.0}

        if paused:
            cv2.imshow("GTSRB Sign Recognition – [P]ause [S]creenshot [Q]uit",
                       frame)
            continue

        ret, frame = cap.read()
        if not ret:
            log.warning("Failed to grab frame")
            break

        frame_count += 1
        # FPS calculation (rolling over 10 frames)
        if frame_count % 10 == 0:
            t_now = time.perf_counter()
            fps = 10 / (t_now - t_fps)
            t_fps = t_now

        # Run inference every 3 frames to maintain speed
        if frame_count % 3 == 0:
            result = predictor.predict(frame)
            if result["confidence"] >= CONFIDENCE_THRESHOLD:
                prediction_cache = result

        # Draw overlay
        output = predictor.draw_prediction_overlay(
            frame,
            label=prediction_cache.get("label", "–"),
            confidence=prediction_cache.get("confidence", 0.0),
        )
        draw_fps(output, fps)

        cv2.imshow(
            "GTSRB Sign Recognition – [P]ause [S]creenshot [Q]uit",
            output,
        )

    cap.release()
    cv2.destroyAllWindows()
    log.info("Webcam stopped.")


def _save_screenshot(frame: np.ndarray, pred: dict, out_dir: Path):
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    label_safe = pred.get("label", "unknown").replace(" ", "_")
    path = out_dir / f"{ts}_{label_safe}.png"
    cv2.imwrite(str(path), frame)
    log.info(f"Screenshot saved → {path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width",  type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    args = parser.parse_args()
    run_webcam(args.camera, args.width, args.height)
