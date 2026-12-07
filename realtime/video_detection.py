"""
Offline video file traffic sign detection.

Usage:
    python realtime/video_detection.py --input video.mp4 --output output.mp4
"""

import argparse
import logging
import os
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from app.services.predictor import TrafficSignPredictor
from app.utils.image_utils import draw_fps
from app.core.config import CONFIDENCE_THRESHOLD, RESULTS_DIR

log = logging.getLogger(__name__)


def process_video(input_path: str,
                  output_path: str | None = None,
                  display: bool = False,
                  skip_frames: int = 2) -> dict:
    """
    Run traffic sign detection on every (skip_frames)-th frame.

    Args:
        input_path:   path to source video
        output_path:  path to annotated output video (None = don't save)
        display:      show live preview window
        skip_frames:  run inference every N frames (1 = every frame)

    Returns:
        dict with processing statistics
    """
    predictor = TrafficSignPredictor()
    predictor.load()

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {input_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 25
    width   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    log.info(f"Video: {total_frames} frames @ {fps_src:.1f} fps "
             f"({width}×{height})")

    writer = None
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, fps_src, (width, height))

    frame_idx = 0
    detection_count = 0
    t_start = time.perf_counter()
    last_result = {"label": "–", "confidence": 0.0}

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Inference on every Nth frame
        if frame_idx % skip_frames == 0:
            result = predictor.predict(frame)
            if result["confidence"] >= CONFIDENCE_THRESHOLD:
                last_result = result
                detection_count += 1

        # Annotate
        elapsed = time.perf_counter() - t_start
        fps_proc = (frame_idx + 1) / elapsed if elapsed > 0 else 0
        output = predictor.draw_prediction_overlay(
            frame,
            label=last_result["label"],
            confidence=last_result["confidence"],
        )
        draw_fps(output, fps_proc)

        if writer:
            writer.write(output)
        if display:
            cv2.imshow("Video Detection – Q to quit", output)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break

        frame_idx += 1
        if frame_idx % 100 == 0:
            pct = frame_idx / total_frames * 100 if total_frames else 0
            log.info(f"  {frame_idx}/{total_frames} ({pct:.0f}%)")

    cap.release()
    if writer:
        writer.release()
    if display:
        cv2.destroyAllWindows()

    stats = {
        "frames_processed": frame_idx,
        "detections":       detection_count,
        "duration_s":       round(time.perf_counter() - t_start, 2),
        "fps_avg":          round(frame_idx / (time.perf_counter() - t_start), 1),
    }
    log.info(f"Video processing complete: {stats}")
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",   required=True)
    parser.add_argument("--output",  default=None)
    parser.add_argument("--display", action="store_true")
    parser.add_argument("--skip",    type=int, default=2)
    args = parser.parse_args()
    process_video(args.input, args.output, args.display, args.skip)
