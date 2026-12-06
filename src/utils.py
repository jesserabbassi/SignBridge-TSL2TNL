"""Shared metrics and artifact helpers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support


def evaluate_predictions(y_true, y_pred, labels: list[int], label_to_word: dict[int, str]) -> dict:
    """Build consistent, JSON-serializable classification metrics."""
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(p), "recall_macro": float(r), "f1_macro": float(f1),
        "classification_report": classification_report(y_true, y_pred, labels=labels,
            target_names=[label_to_word[i] for i in labels], output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "labels": [label_to_word[i] for i in labels], "samples": int(len(y_true)),
    }


def save_json(data: dict, path: str | Path) -> None:
    """Write UTF-8 JSON, creating parent directory."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Not JSON serializable: {type(value).__name__}")
