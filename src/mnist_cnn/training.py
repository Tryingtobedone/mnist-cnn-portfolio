"""Compilation, training, and checkpoint management."""

from pathlib import Path

import tensorflow as tf

from .config import ExperimentConfig


def compile_model(model: tf.keras.Model, config: ExperimentConfig) -> tf.keras.Model:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(config.learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def checkpoint_callback(
    config: ExperimentConfig, model_name: str, has_validation_data: bool
) -> tf.keras.callbacks.Callback:
    """Create the best-checkpoint callback without starting model training."""
    checkpoint = Path(config.checkpoint_path(model_name))
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    monitor = "val_accuracy" if has_validation_data else "accuracy"
    return tf.keras.callbacks.ModelCheckpoint(
        checkpoint, monitor=monitor, save_best_only=True, mode="max"
    )


def fit_model(
    model: tf.keras.Model,
    images,
    labels,
    config: ExperimentConfig,
    model_name: str,
    validation_data=None,
) -> tf.keras.callbacks.History:
    callbacks = [checkpoint_callback(config, model_name, validation_data is not None)]
    return model.fit(
        images,
        labels,
        batch_size=config.batch_size,
        epochs=config.epochs,
        validation_data=validation_data,
        callbacks=callbacks,
    )


def load_checkpoint(path: str | Path) -> tf.keras.Model:
    return tf.keras.models.load_model(path)
