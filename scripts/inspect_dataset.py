"""Inspect dataset structure and image readability."""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data_preprocessing import load_dataset_from_directory, validate_dataset
from src.dataset_cli import add_dataset_arguments, resolve_cli_dataset
from src.cloud_config import env_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_dataset_arguments(parser)
    parser.add_argument("--output", type=Path, default=env_path("TUNSL_DATASET_REPORT", "outputs/metrics/dataset_report.json"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    df, word_to_label, _ = load_dataset_from_directory(resolve_cli_dataset(args))
    report = validate_dataset(df)
    report["label_mapping"] = word_to_label
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "errors"}, indent=2, ensure_ascii=False))
    return int(report["corrupt"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
