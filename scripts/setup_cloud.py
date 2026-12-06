"""Prepare a Kaggle/Colab runtime without replacing its TensorFlow install."""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path
from urllib.request import urlopen

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"


def download_if_missing(target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file() and target.stat().st_size > 0:
        print(f"MediaPipe task asset already exists: {target}")
        return
    print(f"Downloading MediaPipe task asset to {target}")
    with urlopen(MODEL_URL, timeout=60) as response, target.open("wb") as output:
        while chunk := response.read(1024 * 1024):
            output.write(chunk)
    print(f"Downloaded {target.stat().st_size:,} bytes")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(os.environ.get("TUNSL_LANDMARKER", "models/hand_landmarker.task")))
    parser.add_argument("--no-download", action="store_true", help="Only verify the asset")
    args = parser.parse_args()
    if args.no_download:
        if not args.output.is_file():
            raise FileNotFoundError(args.output)
    else:
        download_if_missing(args.output)
    digest = hashlib.sha256(args.output.read_bytes()).hexdigest()
    print(f"hand_landmarker.task sha256: {digest}")
    try:
        import tensorflow as tf
        print(f"Python: {sys.version.split()[0]}")
        print(f"TensorFlow: {tf.__version__}")
        print(f"Visible GPUs: {tf.config.list_physical_devices('GPU')}")
    except ImportError as exc:
        print(f"TensorFlow verification unavailable: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
