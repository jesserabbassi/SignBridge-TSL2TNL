"""Extract MediaPipe features and train XGBoost classifier."""
from __future__ import annotations

import argparse
import hashlib
import logging
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data_preprocessing import create_train_val_split, load_dataset_from_directory
from src.cloud_config import configure_cache, env_path
from src.dataset_cli import add_dataset_arguments, resolve_cli_dataset
from src.hybrid_model import HandLandmarkProcessor, create_landmark_dataset, create_xgboost_model, save_hybrid_model
from src.resnet_model import save_label_mapping
from src.utils import evaluate_predictions, save_json


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_dataset_arguments(parser)
    parser.add_argument("--landmarker", type=Path, default=env_path("TUNSL_LANDMARKER", "models/hand_landmarker.task"))
    parser.add_argument("--output", type=Path, default=env_path("TUNSL_OUTPUT_DIR", "outputs"))
    parser.add_argument("--cache-dir", type=Path, default=env_path("TUNSL_CACHE_DIR", "outputs/cache"))
    parser.add_argument("--limit-per-class", type=int, default=0, help="Use a stratified subset for a smoke run")
    parser.add_argument("--estimators", type=int, default=300)
    parser.add_argument("--resume", action="store_true", help="Continue from the latest hybrid checkpoint")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    configure_cache(args.cache_dir)
    df, word_to_label, label_to_word = load_dataset_from_directory(resolve_cli_dataset(args))
    if args.limit_per_class > 0:
        df = df.groupby("word", group_keys=False).head(args.limit_per_class).reset_index(drop=True)
    train_df, val_df = create_train_val_split(df)
    cache_key = hashlib.sha256(("\n".join(train_df.image_path.tolist() + val_df.image_path.tolist()) + str(args.landmarker.stat().st_mtime_ns)).encode()).hexdigest()[:16]
    cache_file = args.cache_dir / f"hybrid_features_{cache_key}.npz"
    processor = None
    try:
        if cache_file.is_file():
            cached = np.load(cache_file)
            X_train, y_train, X_val, y_val = cached["X_train"], cached["y_train"], cached["X_val"], cached["y_val"]
            logging.info("Loaded cached MediaPipe features: %s", cache_file)
        else:
            processor = HandLandmarkProcessor(args.landmarker)
            X_train, y_train, _ = create_landmark_dataset(train_df.image_path, train_df.label_encoded, processor)
            X_val, y_val, _ = create_landmark_dataset(val_df.image_path, val_df.label_encoded, processor)
            np.savez_compressed(cache_file, X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val)
    finally:
        if processor:
            processor.close()
    if not len(X_train) or not len(X_val):
        raise RuntimeError("MediaPipe could not extract features for train and validation data")
    checkpoint_path = args.output / "checkpoints" / "hybrid_checkpoint.json"
    model = create_xgboost_model(len(word_to_label), n_estimators=min(50, args.estimators))
    booster = None
    if args.resume and checkpoint_path.is_file():
        model.load_model(str(checkpoint_path))
        booster = model.get_booster()
    completed = booster.num_boosted_rounds() if booster is not None else 0
    while completed < args.estimators:
        step = min(50, args.estimators - completed)
        model.set_params(n_estimators=step)
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False, xgb_model=booster)
        completed += step
        booster = model.get_booster()
        model.save_model(str(checkpoint_path))
        logging.info("Saved hybrid checkpoint after %d/%d estimators", completed, args.estimators)
    pred = model.predict(X_val)
    metrics = evaluate_predictions(y_val, pred, list(label_to_word), label_to_word)
    metrics["extraction"] = {"train_images": len(train_df), "train_features": len(y_train),
                             "validation_images": len(val_df), "validation_features": len(y_val)}
    save_hybrid_model(model, filepath=args.output / "checkpoints" / "hybrid_model.json")
    save_label_mapping(label_to_word, args.output / "checkpoints" / "labels.json")
    save_json({"landmarker": str(args.landmarker.resolve()), "feature_count": 128,
               "labels": label_to_word}, args.output / "checkpoints" / "hybrid_metadata.json")
    save_json(metrics, args.output / "metrics" / "hybrid.json")
    print({k: metrics[k] for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro", "samples")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
