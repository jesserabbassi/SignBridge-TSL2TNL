"""MediaPipe hand pose features with an XGBoost sign classifier."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from xgboost import XGBClassifier

LOGGER = logging.getLogger(__name__)
FEATURE_COUNT = 2 * (1 + 21 * 3)


class HandLandmarkProcessor:
    """Extract fixed-size, left/right ordered world landmark features."""

    def __init__(self, model_path: str | Path, *, num_hands: int = 2):
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"MediaPipe hand landmarker model not found: {self.model_path}. Download hand_landmarker.task and pass its path.")
        options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(self.model_path)),
            num_hands=num_hands,
        )
        self.detector = vision.HandLandmarker.create_from_options(options)

    def close(self) -> None:
        """Release MediaPipe resources."""
        self.detector.close()

    def detect_landmarks(self, image_path_or_array):
        """Run image mode detection from path or RGB numpy array."""
        if isinstance(image_path_or_array, (str, Path)):
            image = cv2.imread(str(image_path_or_array), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Cannot read image: {image_path_or_array}")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image = np.asarray(image_path_or_array)
            if image.ndim != 3 or image.shape[2] != 3:
                raise ValueError("Expected an RGB image array with shape (height, width, 3)")
            if image.dtype != np.uint8:
                image = np.clip(image, 0, 255).astype(np.uint8)
        return self.detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(image)))


def process_detection(detection_result) -> np.ndarray:
    """Encode two hands in stable left/right slots (128 float features)."""
    features = np.zeros(FEATURE_COUNT, dtype=np.float32)
    landmarks = getattr(detection_result, "hand_world_landmarks", None) or []
    handedness = getattr(detection_result, "handedness", None) or []
    for idx, hand in enumerate(landmarks[:2]):
        category = handedness[idx][0].category_name.lower() if idx < len(handedness) and handedness[idx] else ""
        slot = 0 if category == "left" else 1 if category == "right" else idx
        offset = slot * 64
        features[offset] = float(handedness[idx][0].score) if idx < len(handedness) and handedness[idx] else 0.0
        for point_idx, point in enumerate(hand[:21]):
            start = offset + 1 + point_idx * 3
            features[start:start + 3] = (point.x, point.y, point.z)
    return features


def create_landmark_dataset(image_paths, labels, processor: HandLandmarkProcessor):
    """Extract features, skipping unreadable images but retaining no-hand examples."""
    features: list[np.ndarray] = []
    valid_labels: list[int] = []
    valid_indices: list[int] = []
    for idx, (image_path, label) in enumerate(zip(image_paths, labels)):
        try:
            features.append(process_detection(processor.detect_landmarks(image_path)))
            valid_labels.append(int(label))
            valid_indices.append(idx)
        except (OSError, ValueError, cv2.error) as exc:
            LOGGER.warning("Skipping image %s: %s", image_path, exc)
    return np.asarray(features, dtype=np.float32).reshape((-1, FEATURE_COUNT)), np.asarray(valid_labels, dtype=np.int32), valid_indices


def create_xgboost_model(num_classes: int, **kwargs):
    """Build reproducible CPU XGBoost multiclass classifier."""
    params = {
        "n_estimators": 300, "max_depth": 5, "learning_rate": 0.05,
        "subsample": 0.85, "colsample_bytree": 0.85,
        "objective": "multi:softprob", "num_class": num_classes,
        "eval_metric": "mlogloss", "random_state": 42, "n_jobs": -1,
    }
    params.update(kwargs)
    return XGBClassifier(**params)


def train_hybrid_model(X_train, y_train, X_val, y_val, num_classes: int, **kwargs):
    """Fit XGBoost and return model plus validation accuracy."""
    model = create_xgboost_model(num_classes, **kwargs)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    accuracy = float(np.mean(model.predict(X_val) == y_val)) if len(y_val) else float("nan")
    return model, accuracy


def save_hybrid_model(model, processor=None, filepath: str | Path = "outputs/checkpoints/hybrid_model.json"):
    """Save XGBoost model; landmark model path belongs in companion metadata."""
    del processor
    target = Path(filepath)
    target.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(target))


def load_hybrid_model(filepath: str | Path = "outputs/checkpoints/hybrid_model.json",
                      landmark_model_path: str | Path | None = None):
    """Load model and optional MediaPipe processor."""
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"XGBoost model not found: {path}")
    model = XGBClassifier()
    model.load_model(str(path))
    processor = HandLandmarkProcessor(landmark_model_path) if landmark_model_path else None
    return model, processor


def predict_single_image(image_path_or_array, model_path="outputs/checkpoints/hybrid_model.json",
                         landmark_model_path="hand_landmarker.task", label_to_word=None):
    """Predict from an image using MediaPipe then XGBoost."""
    if label_to_word is None:
        raise ValueError("label_to_word mapping is required")
    model, processor = load_hybrid_model(model_path, landmark_model_path)
    try:
        feature = process_detection(processor.detect_landmarks(image_path_or_array))[None, :]
        probs = model.predict_proba(feature)[0]
        order = np.argsort(probs)[::-1][:3]
        top = [(label_to_word[int(i)], float(probs[i])) for i in order]
        return {"predicted_class": top[0][0], "confidence": top[0][1], "class_index": int(order[0]), "top_3_predictions": top}
    finally:
        processor.close()


def evaluate_hybrid_model(X_test, y_test, model_path="outputs/checkpoints/hybrid_model.json",
                          landmark_model_path=None):
    """Evaluate an existing model on an extracted landmark feature matrix."""
    model, processor = load_hybrid_model(model_path, landmark_model_path)
    try:
        pred = model.predict(X_test)
        from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
        return {"accuracy": float(accuracy_score(y_test, pred)),
                "classification_report": classification_report(y_test, pred, output_dict=True, zero_division=0),
                "confusion_matrix": confusion_matrix(y_test, pred).tolist(), "num_samples": len(y_test)}
    finally:
        if processor:
            processor.close()
