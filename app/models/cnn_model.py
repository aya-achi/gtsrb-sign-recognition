"""
MobileNetV2 transfer-learning model for traffic sign classification.
ImageNet-pretrained base (frozen) + classification head for 43 classes.
"""

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.optimizers import Adam
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from app.core.config import IMG_SIZE, IMG_CHANNELS, NUM_CLASSES, LEARNING_RATE


def build_cnn_model(num_classes: int = NUM_CLASSES,
                    input_shape: tuple = (*IMG_SIZE, IMG_CHANNELS),
                    learning_rate: float = LEARNING_RATE) -> tf.keras.Model:
    """
    Build and compile a MobileNetV2 transfer-learning model.

    The ImageNet-pretrained base is frozen; only the classification head is
    trained. Inputs must be RGB, scaled with mobilenet_v2.preprocess_input.

    Args:
        num_classes:    number of traffic sign categories
        input_shape:    (H, W, C), default 224×224×3
        learning_rate:  initial Adam lr for the head

    Returns:
        Compiled Keras model
    """
    base_model = MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
        pooling=None,
    )
    base_model.trainable = False

    inputs = layers.Input(shape=input_shape, name="image_input")
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.3, name="drop_head1")(x)
    x = layers.Dense(256, activation="relu", name="dense_head")(x)
    x = layers.Dropout(0.2, name="drop_head2")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = models.Model(inputs, outputs, name="GTSRB_TrafficSign_MobileNetV2")
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def get_callbacks(checkpoint_path: str,
                  patience_es: int = 10,
                  patience_lr: int = 5):
    """Return standard training callbacks."""
    return [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_path,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=patience_es,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=patience_lr,
            min_lr=1e-7,
            verbose=1,
        ),
        tf.keras.callbacks.TensorBoard(
            log_dir="results/logs",
            histogram_freq=1,
        ),
    ]


if __name__ == "__main__":
    model = build_cnn_model()
    model.summary()
