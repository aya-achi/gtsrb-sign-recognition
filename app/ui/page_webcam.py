"""
Webcam page: recognise the sign in a photo taken with the browser's camera.
"""

import streamlit as st
from PIL import Image

from app.core.config import CONFIDENCE_THRESHOLD
from app.ui.components import empty_state, page_header, show_prediction
from app.utils.image_utils import pil_to_cv2


def render():
    page_header("Webcam", "Hold a traffic sign close to the camera and take a photo. "
                          "Your browser will ask for permission to use the camera.")

    left, right = st.columns(2, gap="large")
    with left:
        photo = st.camera_input("Camera")
        threshold = st.slider(
            "Confidence threshold", 10, 99, round(CONFIDENCE_THRESHOLD * 100), format="%d%%",
            help="Below this confidence, a warning is shown and the result is not "
                 "saved in the history.",
        ) / 100
    with right:
        if photo is None:
            empty_state("No photo yet", "The predicted sign and its confidence will appear here.")
        else:
            show_prediction(pil_to_cv2(Image.open(photo)), "webcam", threshold)
