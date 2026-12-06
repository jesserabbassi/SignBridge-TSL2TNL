"""Dataset discovery and image input pipelines for Tunisian Sign Language."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split

LOGGER = logging.getLogger(__name__)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_dataset_from_directory(base_path: str | Path) -> tuple[pd.DataFrame, dict[str, int], dict[int, str]]:
    """Discover class/image pairs at any directory depth.

    The class is the directory directly containing the image. Split folders such
    as ``train`` and ``validation`` are respected and given precedence over a
    generated stratified split.
    """
    root = Path(base_path).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root}")
    rows: list[dict[str, str]] = []
    known_domains = {"demandes", "destinations", "famille", "jours", "transport"}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        relative = path.relative_to(root)
        # Category is a dataset grouping, not a class. Common layout:
        # Data/<category>/<class>/<image> or Data/<class>/<image>.
        parts = relative.parts
        if len(parts) < 2:
            LOGGER.warning("Skipping image without a parent class folder: %s", path)
            continue
        parts_lower = [part.lower() for part in relative.parts]
        split_names = {"train", "training", "val", "valid", "validation", "test", "testing"}
        split = ""
        split_index = -1
        for index, part in enumerate(parts_lower[:-1]):
            if part in split_names:
                split, split_index = part, index
                break
        if split_index >= 0:
            class_dir = path.parents[len(parts_lower) - 1 - split_index]
            # For <domain>/<class>/<split>/<image>, split's parent is class.
            # For <domain>/<split>/<image>, domain is a single aggregate label.
            if class_dir.name.lower() in split_names:
                class_dir = class_dir.parent
        else:
            class_dir = path.parent
        ancestors = [part.lower() for part in path.relative_to(root).parts[:-1]]
        if len(ancestors) >= 2 and ancestors[0] in known_domains:
            class_components = [part for part in relative.parts[:-1] if part.lower() not in split_names]
            if len(class_components) < 2:
                LOGGER.warning("Skipping image without a class folder beneath domain: %s", path)
                continue
            label = class_components[1]
        else:
            label = class_dir.name
        if label.lower() in {"train", "training", "val", "valid", "validation", "test", "testing"}:
            LOGGER.warning("Could not infer class for %s", path)
            continue
        rows.append({"image_path": str(path), "word": label, "split": split, "domain": path.relative_to(root).parts[0]})
    if not rows:
        raise ValueError(f"No supported images found under {root}")
    df = pd.DataFrame(rows).drop_duplicates("image_path").reset_index(drop=True)
    word_to_label = {word: index for index, word in enumerate(sorted(df["word"].unique()))}
    df["label_encoded"] = df["word"].map(word_to_label).astype("int32")
    LOGGER.info("Discovered %d images across %d classes", len(df), len(word_to_label))
    return df, word_to_label, {value: key for key, value in word_to_label.items()}


def validate_dataset(df: pd.DataFrame) -> dict[str, object]:
    """Check image readability and report class/split counts."""
    valid: list[bool] = []
    errors: list[str] = []
    for path in df["image_path"]:
        try:
            image = tf.io.read_file(path)
            tf.io.decode_image(image, channels=3, expand_animations=False)
            valid.append(True)
        except (tf.errors.OpError, OSError, ValueError) as exc:
            valid.append(False)
            errors.append(f"{path}: {exc}")
    return {
        "images": len(df), "readable": sum(valid), "corrupt": len(valid) - sum(valid),
        "classes": df.groupby("word").size().sort_index().to_dict(),
        "splits": df.groupby("split").size().to_dict(), "errors": errors,
    }


def create_train_val_split(
    df: pd.DataFrame, test_size: float = 0.15, random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Use supplied train/validation directories when available; otherwise stratify."""
    train = df[df["split"].isin(["train", "training"])].copy()
    val = df[df["split"].isin(["val", "valid", "validation"])].copy()
    if not train.empty and not val.empty:
        missing = set(df.word.unique()) - set(train.word.unique()) | (set(df.word.unique()) - set(val.word.unique()))
        if not missing:
            return train.reset_index(drop=True), val.reset_index(drop=True)
        LOGGER.warning("Provided split folders omit classes %s; using stratified split", sorted(missing))
    eligible = df[~df["split"].isin(["test", "testing"])].copy()
    counts = eligible["word"].value_counts()
    n_classes = len(counts)
    val_count = max(int(round(len(eligible) * test_size)), n_classes)
    val_count = min(val_count, len(eligible) - n_classes)
    stratify = eligible["word"] if n_classes and counts.min() >= 2 and val_count >= n_classes else None
    train, val = train_test_split(eligible, test_size=val_count, random_state=random_state, stratify=stratify)
    return train.reset_index(drop=True), val.reset_index(drop=True)


def preprocess_image(image_path: tf.Tensor, label: tf.Tensor, img_height: int = 224, img_width: int = 224):
    """Decode, resize, and scale image to float32 [0, 1]."""
    encoded = tf.io.read_file(image_path)
    image = tf.io.decode_image(encoded, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, [img_height, img_width], antialias=True)
    return tf.cast(image, tf.float32) / 255.0, tf.cast(label, tf.int32)


def create_tensorflow_datasets(
    train_df: pd.DataFrame, val_df: pd.DataFrame, batch_size: int = 32,
    img_height: int = 224, img_width: int = 224,
):
    """Create deterministic, prefetched training and validation datasets."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    def make(frame: pd.DataFrame, training: bool):
        ds = tf.data.Dataset.from_tensor_slices((frame.image_path.to_numpy(), frame.label_encoded.to_numpy()))
        if training:
            ds = ds.shuffle(len(frame), seed=42, reshuffle_each_iteration=True)
        ds = ds.map(lambda path, label: preprocess_image(path, label, img_height, img_width),
                    num_parallel_calls=tf.data.AUTOTUNE)
        return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return make(train_df, True), make(val_df, False)


def create_augmentation_layer():
    """Mild image augmentations applied on the fly during model training."""
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.04),
        tf.keras.layers.RandomZoom(0.1),
        tf.keras.layers.RandomContrast(0.15),
    ], name="data_augmentation")


def get_complete_preprocessing_pipeline(
    base_path: str | Path, batch_size: int = 32, test_size: float = 0.15,
    img_height: int = 224, img_width: int = 224, num_augmentations: int = 0,
):
    """Compatibility wrapper returning split datasets and label metadata."""
    del num_augmentations
    df, word_to_label, label_to_word = load_dataset_from_directory(base_path)
    train_df, val_df = create_train_val_split(df, test_size)
    train_ds, val_ds = create_tensorflow_datasets(train_df, val_df, batch_size, img_height, img_width)
    return train_ds, train_ds, val_ds, train_df, val_df, word_to_label, label_to_word
