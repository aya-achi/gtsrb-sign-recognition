"""
Image page: recognise the sign in an uploaded image.
"""

import streamlit as st
from PIL import Image, UnidentifiedImageError

from app.ui.components import empty_state, page_header, show_prediction
from app.utils.image_utils import pil_to_cv2


def render():
    page_header("Image", "Upload a photo of a traffic sign. For the best result, "
                         "crop it so that the sign fills most of the frame.")

    uploaded = st.file_uploader("Photo of a traffic sign (JPG, PNG, BMP or WebP, up to 200 MB)",
                                type=["jpg", "jpeg", "png", "bmp", "webp"])
    if uploaded is None:
        empty_state("No image yet", "The predicted sign and its confidence will appear here.")
        return

    try:
        pil_img = Image.open(uploaded).convert("RGB")
    except (UnidentifiedImageError, OSError):
        st.error("This file cannot be read as an image. Try another JPG or PNG.",
                 icon=":material/error:")
        return

    left, right = st.columns(2, gap="large")
    with left:
        st.image(pil_img, width="stretch")
        st.html(f'<p class="note">{pil_img.width} × {pil_img.height} pixels</p>')
    with right:
        show_prediction(pil_to_cv2(pil_img), "image")
