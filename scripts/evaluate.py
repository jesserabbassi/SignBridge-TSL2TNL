"""Evaluate a saved model on its discovered validation split."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data_preprocessing import create_tensorflow_datasets, create_train_val_split, load_dataset_from_directory
from src.dataset_cli import add_dataset_arguments, resolve_cli_dataset
from src.cloud_config import env_path
from src.hybrid_model import HandLandmarkProcessor, create_landmark_dataset, load_hybrid_model
from src.resnet_model import load_label_mapping
from src.utils import evaluate_predictions, save_json


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["resnet", "hybrid"], required=True)
    add_dataset_arguments(parser)
    parser.add_argument("--output", type=Path, default=env_path("TUNSL_OUTPUT_DIR", "outputs"))
    parser.add_argument("--landmarker", type=Path, default=env_path("TUNSL_LANDMARKER", "models/hand_landmarker.task"))
    args = parser.parse_args()
    df, _, _ = load_dataset_from_directory(resolve_cli_dataset(args))
    _, val_df = create_train_val_split(df)
    mapping = load_label_mapping(args.output / "checkpoints" / "labels.json")
    if args.model == "resnet":
        import tensorflow as tf
        model_path = args.output / "checkpoints" / "resnet_best.keras"
        if not model_path.is_file():
            model_path = args.output / "checkpoints" / "resnet_final.keras"
        model = tf.keras.models.load_model(model_path)
        _, val_ds = create_tensorflow_datasets(val_df, val_df, 16)
        y_pred = model.predict(val_ds, verbose=0).argmax(axis=1)
        y_true = val_df.label_encoded.to_numpy()
    else:
        model, _ = load_hybrid_model(args.output / "checkpoints" / "hybrid_model.json")
        processor = HandLandmarkProcessor(args.landmarker)
        try:
            X, y_true, indices = create_landmark_dataset(val_df.image_path, val_df.label_encoded, processor)
        finally:
            processor.close()
        y_pred = model.predict(X)
    metrics = evaluate_predictions(y_true, y_pred, list(mapping), mapping)
    save_json(metrics, args.output / "metrics" / f"{args.model}_evaluation.json")
    print({k: metrics[k] for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro", "samples")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
