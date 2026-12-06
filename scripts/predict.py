"""Predict the sign shown in one image."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.resnet_model import load_label_mapping, predict_single_image


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["resnet", "hybrid"], required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--landmarker", type=Path, default=Path("models/hand_landmarker.task"))
    args = parser.parse_args()
    mapping = load_label_mapping(args.output / "checkpoints" / "labels.json")
    if args.model == "resnet":
        import tensorflow as tf
        model_path = args.output / "checkpoints" / "resnet_best.keras"
        if not model_path.is_file():
            model_path = args.output / "checkpoints" / "resnet_final.keras"
        if not model_path.is_file():
            raise FileNotFoundError(f"No ResNet checkpoint found under {model_path.parent}")
        result = predict_single_image(tf.keras.models.load_model(model_path), args.image, mapping)
    else:
        from src.hybrid_model import predict_single_image as predict_hybrid
        result = predict_hybrid(args.image, args.output / "checkpoints" / "hybrid_model.json", args.landmarker, mapping)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
