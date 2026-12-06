"""Shared dataset-source CLI arguments."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from src.dataset_sources import resolve_dataset
from src.cloud_config import env_path


def add_dataset_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--source", choices=["local", "kaggle", "github"], default="local")
    parser.add_argument("--data", "--dataset-path", dest="dataset_path", default=None,
                        help="Local dataset directory; kept as --data for compatibility")
    parser.add_argument("--dataset-id", help="Kaggle dataset ID, for example owner/dataset")
    parser.add_argument("--dataset-url", help="Public GitHub repository or ZIP URL")
    parser.add_argument("--dataset-cache", type=Path,
                        default=env_path("TUNSL_DATASET_CACHE", "outputs/cache/datasets"))


def resolve_cli_dataset(args) -> Path:
    path = args.dataset_path or os.environ.get("TUNSL_DATA_DIR") or (env_path("TUNSL_DATA_DIR", "dataset/Data") if args.source == "local" else None)
    return resolve_dataset(args.source, dataset_path=path, dataset_id=args.dataset_id,
                           dataset_url=args.dataset_url, cache_dir=args.dataset_cache)
