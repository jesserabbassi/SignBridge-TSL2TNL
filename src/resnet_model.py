"""ResNet50 transfer learning, persistence, and single-image inference."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import ResNet50, resnet50


def create_resnet50_model(num_classes: int, input_shape: tuple[int, int, int] = (224, 224, 3), *, pretrained: bool = True):
    """Build a ResNet50 classifier. Inputs use float32 RGB [0, 1]."""
    if num_classes < 2:
        raise ValueError("At least two classes are required")
    backbone = ResNet50(include_top=False, weights="imagenet" if pretrained else None,
                        input_shape=input_shape, pooling="avg")
    backbone.trainable = False
    inputs = tf.keras.Input(shape=input_shape, name="image")
    x = resnet50.preprocess_input(inputs * 255.0)
    x = backbone(x, training=False)
    x = tf.keras.layers.Dropout(0.35)(x)
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="class_probabilities")(x)
    return tf.keras.Model(inputs, outputs, name="tunSL_ResNet50")


def compile_resnet_model(model, learning_rate: float = 1e-3):
    """Compile classifier for integer encoded labels."""
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])


def create_resnet_callbacks(checkpoint_path: str | Path = "outputs/checkpoints/resnet_best.keras",
                            latest_path: str | Path = "outputs/checkpoints/resnet_latest.keras",
                            backup_dir: str | Path = "outputs/checkpoints/resnet_backup"):
    """Create callbacks that save a reloadable best model."""
    path = Path(checkpoint_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    latest = Path(latest_path)
    latest.parent.mkdir(parents=True, exist_ok=True)
    return [
        tf.keras.callbacks.BackupAndRestore(backup_dir=str(backup_dir), delete_checkpoint=False),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=2, factor=0.5, min_lr=1e-6),
        tf.keras.callbacks.ModelCheckpoint(str(path), monitor="val_loss", save_best_only=True),
        tf.keras.callbacks.ModelCheckpoint(str(latest), save_best_only=False, save_freq="epoch"),
    ]


def train_resnet_model(model, train_ds, val_ds, epochs: int = 20, callbacks=None):
    """Fit the ResNet classifier."""
    return model.fit(train_ds, validation_data=val_ds, epochs=epochs,
                     callbacks=callbacks or create_resnet_callbacks())


def save_label_mapping(label_to_word: dict[int, str], path: str | Path) -> None:
    """Persist label mapping as JSON with string keys."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({str(k): v for k, v in label_to_word.items()}, indent=2, ensure_ascii=False), encoding="utf-8")


def load_label_mapping(path: str | Path) -> dict[int, str]:
    """Load integer-to-class mapping, with clear errors."""
    mapping_path = Path(path)
    if not mapping_path.is_file():
        raise FileNotFoundError(f"Label mapping not found: {mapping_path}")
    return {int(k): str(v) for k, v in json.loads(mapping_path.read_text(encoding="utf-8")).items()}


def predict_single_image(model, image_path: str | Path, label_to_word: dict[int, str],
                         img_height: int = 224, img_width: int = 224, top_k: int = 3):
    """Predict a sign from one image and return confidence-ranked results."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")
    try:
        raw = tf.io.read_file(str(path))
        image = tf.io.decode_image(raw, channels=3, expand_animations=False)
        image = tf.image.resize(image, [img_height, img_width], antialias=True)
    except (tf.errors.OpError, ValueError) as exc:
        raise ValueError(f"Cannot decode image {path}: {exc}") from exc
    probabilities = model.predict(tf.expand_dims(tf.cast(image, tf.float32) / 255.0, 0), verbose=0)[0]
    indices = np.argsort(probabilities)[::-1][:max(1, min(top_k, len(probabilities)))]
    if any(int(i) not in label_to_word for i in indices):
        raise ValueError("Model output classes do not match the supplied label mapping")
    top = [{"label": label_to_word[int(i)], "confidence": float(probabilities[i])} for i in indices]
    return {"predicted_class": top[0]["label"], "confidence": top[0]["confidence"],
            "class_index": int(indices[0]), "top_k_predictions": top}


def predict_image_array(model, image_array, label_to_word, img_height: int | None = None, img_width: int | None = None):
    """Compatibility helper for a decoded RGB image array."""
    image = tf.convert_to_tensor(image_array)
    if image.dtype.is_integer:
        image = tf.cast(image, tf.float32) / 255.0
    else:
        image = tf.cast(image, tf.float32)
    shape = model.input_shape[1:3]
    height = img_height or int(shape[0] or 224)
    width = img_width or int(shape[1] or 224)
    image = tf.image.resize(image, [height, width])
    probabilities = model.predict(image[None, ...], verbose=0)[0]
    index = int(np.argmax(probabilities))
    if index not in label_to_word:
        raise ValueError("Model output does not match label mapping")
    return {"predicted_class": label_to_word[index], "confidence": float(probabilities[index]), "class_index": index}


def build_complete_resnet_model(num_classes: int, input_shape=(224, 224, 3), learning_rate: float = 1e-3):
    """Build and compile ResNet50 classifier."""
    model = create_resnet50_model(num_classes, input_shape)
    compile_resnet_model(model, learning_rate)
    return model


def get_model_info(model):
    """Return parameter counts for logs and reports."""
    return {"parameters": int(model.count_params()),
            "trainable_parameters": int(sum(np.prod(w.shape) for w in model.trainable_weights))}
