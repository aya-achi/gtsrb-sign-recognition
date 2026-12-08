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


def unfreeze_top_layers(model: tf.keras.Model,
                        num_layers: int = 50,
                        learning_rate: float = 1e-5) -> int:
    """
    Make the last `num_layers` layers of the MobileNetV2 base trainable and
    recompile. BatchNormalization layers stay frozen.

    Returns:
        Number of base layers with trainable weights
    """
    base = next(l for l in model.layers if isinstance(l, tf.keras.Model))
    base.trainable = True
    first = len(base.layers) - num_layers
    for i, layer in enumerate(base.layers):
        layer.trainable = (i >= first and
                           not isinstance(layer, layers.BatchNormalization))
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return sum(bool(l.trainable_weights) for l in base.layers)


def get_callbacks(checkpoint_path: str,
                  log_dir: str,
                  stage: str,
                  patience_es: int = 4,
                  patience_lr: int = 2,
                  best_so_far: float | None = None):
    """
    Return the callbacks for one training stage.

    best_so_far: val_accuracy the checkpoint must beat before being replaced.
    """
    return [
        tf.keras.callbacks.BackupAndRestore(f"{log_dir}/backup_{stage}"),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_path,
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            initial_value_threshold=best_so_far,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            mode="max",
            patience=patience_es,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_accuracy",
            mode="max",
            factor=0.5,
            patience=patience_lr,
            min_lr=1e-7,
            verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(f"{log_dir}/{stage}.csv", append=True),
    ]


if __name__ == "__main__":
    model = build_cnn_model()
    model.summary()
