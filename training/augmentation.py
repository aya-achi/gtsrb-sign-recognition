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

    No flips: mirroring turns e.g. "Turn Left" into "Turn Right".
    """
    return tf.keras.Sequential([
        tf.keras.layers.RandomRotation(10 / 360, seed=seed),      # ±10°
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
    Build a tf.data.Dataset with MobileNetV2 preprocessing.

    Images are read batch by batch, so X can be a memory-mapped array
    (np.load(..., mmap_mode="r")) that is larger than the available RAM.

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
    y = np.asarray(y, dtype=np.int32)
    ds = tf.data.Dataset.range(len(X))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(X), seed=42)
    ds = ds.batch(batch_size)

    aug = get_augmentation_layer() if augment else None

    def _read(idx):
        return np.asarray(X[idx], dtype=np.float32), y[idx]

    def _prepare(idx):
        x, labels = tf.numpy_function(_read, [idx], (tf.float32, tf.int32))
        x = tf.ensure_shape(x, (None, *X.shape[1:]))
        labels = tf.ensure_shape(labels, (None,))
        x = _scale_to_255(x)
        if aug is not None:
            x = aug(x, training=True)
        x = tf.reverse(x, axis=[-1])           # BGR → RGB
        return preprocess_input(x), labels     # [0, 255] → [-1, 1]

    return ds.map(_prepare, num_parallel_calls=2).prefetch(2)
