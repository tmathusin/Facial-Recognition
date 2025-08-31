from typing import Tuple
import tensorflow as tf
from tensorflow.keras import layers, models


def build_cnn(input_shape: Tuple[int, int, int], num_classes: int, dropout: float = 0.3) -> tf.keras.Model:
    inputs = layers.Input(shape=input_shape)
    x = inputs

    x = layers.Conv2D(32, (3, 3), padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPool2D()(x)

    x = layers.Conv2D(64, (3, 3), padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPool2D()(x)

    x = layers.Conv2D(128, (3, 3), padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPool2D()(x)

    x = layers.Flatten()(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    model = models.Model(inputs, outputs, name="cnn_orl")
    return model


def build_mobilenetv2(
    input_shape: Tuple[int, int, int],
    num_classes: int,
    train_base: bool = False,
) -> tf.keras.Model:
    inputs = layers.Input(shape=input_shape)        # e.g., (160, 160, 1)
    x = inputs

    # 1) Grayscale -> RGB using Keras-only ops (no tf.image.*)
    if input_shape[-1] == 1:
        # repeat the single channel 3 times along the channel axis
        x = layers.Concatenate(axis=-1)([x, x, x])  # -> (H, W, 3)

    # 2) Scale from [0,1] to [-1,1] (MobileNetV2 expectation)
    # (the tf.data pipeline already divides by 255, so inputs are in [0,1])
    x = layers.Rescaling(scale=2.0, offset=-1.0)(x)

    # 3) Build backbone WITHOUT input_shape and feed our tensor directly
    base = tf.keras.applications.MobileNetV2(
        include_top=False,
        weights="imagenet",
        pooling="avg",
    )
    base.trainable = train_base

    x = base(x, training=False)      # important: call with our tensor
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    model = models.Model(inputs, outputs, name="mobilenetv2_orl")
    return model