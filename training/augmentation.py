"""
Data augmentation and MobileNetV2 preprocessing for tf.data pipelines.
"""

import tensorflow as tf
import numpy as np
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


def get_augmentation_layer(seed: int = 42) -> tf.keras.Sequential:
    """
    Returns a Sequential augmentation model applied during training.
    Expects float32 images in [0, 255].
    """
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal", seed=seed),
        tf.keras.layers.RandomRotation(0.1, seed=seed),
        tf.keras.layers.RandomZoom((-0.1, 0.1), seed=seed),
        tf.keras.layers.RandomTranslation(0.1, 0.1, seed=seed),
        tf.keras.layers.RandomBrightness(0.15, seed=seed),
        tf.keras.layers.RandomContrast(0.15, seed=seed),
    ], name="augmentation")


def _scale_to_255(x: tf.Tensor) -> tf.Tensor:
    """Map legacy [0, 1] arrays to [0, 255] for MobileNet preprocessing."""
    return tf.cond(
        tf.reduce_max(x) <= 1.0,
        lambda: x * 255.0,
        lambda: x,
    )


def make_dataset(X: np.ndarray,
                 y: np.ndarray,
                 batch_size: int = 32,
                 augment: bool = False,
                 shuffle: bool = True) -> tf.data.Dataset:
    """
    Build a tf.data.Dataset from numpy arrays with MobileNetV2 preprocessing.

    Args:
        X:          (N, H, W, 3) BGR images (as read by OpenCV), uint8 [0, 255]
                    or float32 [0, 1]
        y:          (N,) int32 labels
        batch_size: mini-batch size
        augment:    apply random augmentation (training only)
        shuffle:    shuffle order each epoch

    Returns:
        tf.data.Dataset ready for model.fit() / evaluate() / predict()
    """
    ds = tf.data.Dataset.from_tensor_slices((X, y))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(X), seed=42)

    aug = get_augmentation_layer() if augment else None

    def _prepare(x, y):
        x = _scale_to_255(tf.cast(x, tf.float32))
        if aug is not None:
            x = aug(x, training=True)
        x = tf.reverse(x, axis=[-1])      # BGR → RGB
        return preprocess_input(x), y     # [0, 255] → [-1, 1]

    ds = ds.map(_prepare, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size)
    return ds.prefetch(tf.data.AUTOTUNE)
