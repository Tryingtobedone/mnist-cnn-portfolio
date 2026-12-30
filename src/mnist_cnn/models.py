"""Model architectures preserved from the academic notebook."""

import tensorflow as tf


def build_fc_model(
    input_shape: tuple[int, int, int] = (28, 28, 1), num_classes: int = 10
) -> tf.keras.Model:
    return tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=input_shape),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dense(num_classes, activation="softmax"),
        ],
        name="fully_connected",
    )


def build_cnn_model(
    input_shape: tuple[int, int, int] = (28, 28, 1), num_classes: int = 10
) -> tf.keras.Model:
    return tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=input_shape),
            tf.keras.layers.Conv2D(24, (3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Conv2D(36, (3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dense(num_classes, activation="softmax"),
        ],
        name="baseline_cnn",
    )


def build_challenge_model(
    dropout_rate: float = 0.5,
    input_shape: tuple[int, int, int] = (28, 28, 1),
    num_classes: int = 10,
) -> tf.keras.Model:
    """Build the notebook's separate challenge CNN experiment."""
    if not 0.0 <= dropout_rate < 1.0:
        raise ValueError("dropout_rate must be in [0, 1)")
    return tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=input_shape),
            tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dropout(dropout_rate),
            tf.keras.layers.Dense(num_classes, activation="softmax"),
        ],
        name="challenge_cnn",
    )


def build_model(name: str, **kwargs) -> tf.keras.Model:
    if name == "fc":
        return build_fc_model(**kwargs)
    if name == "cnn":
        return build_cnn_model(**kwargs)
    if name == "challenge":
        return build_challenge_model(**kwargs)
    raise ValueError(f"unknown model {name!r}; choose 'fc', 'cnn', or 'challenge'")
