"""Train ResNet50 transfer learning model."""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data_preprocessing import create_tensorflow_datasets, create_train_val_split, load_dataset_from_directory, create_augmentation_layer
from src.cloud_config import configure_cache, env_path
from src.dataset_cli import add_dataset_arguments, resolve_cli_dataset
from src.resnet_model import (compile_resnet_model, create_resnet50_model,
                              create_resnet_callbacks, save_label_mapping)
from src.utils import evaluate_predictions, save_json


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_dataset_arguments(parser)
    parser.add_argument("--output", type=Path, default=env_path("TUNSL_OUTPUT_DIR", "outputs"))
    parser.add_argument("--cache-dir", type=Path, default=env_path("TUNSL_CACHE_DIR", "outputs/cache"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--limit-per-class", type=int, default=0, help="Use a stratified subset for a smoke run")
    parser.add_argument("--no-pretrained", action="store_true", help="Do not download ImageNet weights")
    parser.add_argument("--resume", action="store_true", help="Resume from the latest checkpoint/backup when available")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    configure_cache(args.cache_dir)
    data_dir = resolve_cli_dataset(args)
    df, word_to_label, label_to_word = load_dataset_from_directory(data_dir)
    if args.limit_per_class > 0:
        df = df.groupby("word", group_keys=False).head(args.limit_per_class).reset_index(drop=True)
    train_df, val_df = create_train_val_split(df)
    train_ds, val_ds = create_tensorflow_datasets(train_df, val_df, args.batch_size)
    augment = create_augmentation_layer()
    train_ds = train_ds.map(lambda x, y: (augment(x, training=True), y))
    latest = args.output / "checkpoints" / "resnet_latest.keras"
    if args.resume and latest.is_file():
        import tensorflow as tf
        model = tf.keras.models.load_model(latest)
    else:
        model = create_resnet50_model(len(word_to_label), pretrained=not args.no_pretrained)
    compile_resnet_model(model, args.learning_rate)
    checkpoint = args.output / "checkpoints" / "resnet_best.keras"
    history = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs,
                        callbacks=create_resnet_callbacks(checkpoint, latest, args.output / "checkpoints" / "resnet_backup"))
    model.save(args.output / "checkpoints" / "resnet_final.keras")
    save_label_mapping(label_to_word, args.output / "checkpoints" / "labels.json")
    predictions = model.predict(val_ds, verbose=0).argmax(axis=1).tolist()
    y_true = val_df["label_encoded"].tolist()
    metrics = evaluate_predictions(y_true, predictions, list(label_to_word), label_to_word)
    metrics["training_history"] = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    save_json(metrics, args.output / "metrics" / "resnet.json")
    print(json.dumps({k: metrics[k] for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro", "samples")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
