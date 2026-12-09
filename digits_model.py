"""Shared dataset, pipeline and strictly validated single-image inference code."""

from numbers import Real
from pathlib import Path

import joblib
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "artifacts" / "model.joblib"
SEED = 42
DIGITS = np.arange(10)


def split_indices(labels):
    """Preserve original row IDs so the split can be independently audited."""
    return train_test_split(
        np.arange(len(labels)), test_size=0.2, stratify=labels, random_state=SEED
    )


def build_models():
    """Fixed settings, declared before looking at any held-out predictions."""
    return {
        "dummy": Pipeline([("classifier", DummyClassifier(strategy="most_frequent"))]),
        "knn": Pipeline([
            ("scaler", MinMaxScaler()),
            ("classifier", KNeighborsClassifier(n_neighbors=5, weights="distance")),
        ]),
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(C=1.0, max_iter=3000, random_state=SEED)),
        ]),
    }


def validate_pixels(pixels):
    """Accept only a finite numeric 8x8 grid in the dataset's [0, 16] range."""
    try:
        values = np.asarray(pixels, dtype=object)
    except (TypeError, ValueError) as exc:
        raise ValueError("pixels must be a rectangular 8 x 8 numeric matrix") from exc
    if values.shape != (8, 8):
        raise ValueError(f"pixels must have shape (8, 8); received {values.shape}")
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Real) for v in values.flat):
        raise ValueError("every pixel must be a number; booleans and strings are invalid")
    try:
        array = values.astype(np.float64)
    except (ValueError, OverflowError) as exc:
        raise ValueError("pixel values must be finite numbers in [0, 16]") from exc
    if not np.isfinite(array).all() or np.any((array < 0) | (array > 16)):
        raise ValueError("pixel values must be finite numbers in [0, 16]")
    return array.reshape(1, 64)


def load_model(path=DEFAULT_MODEL):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Model not found: {path}. Run python train.py first.")
    # joblib uses pickle; load only this project's trusted artifact.
    model = joblib.load(path)
    if not isinstance(model, Pipeline) or getattr(model, "n_features_in_", None) != 64:
        raise ValueError("model must be a fitted scikit-learn pipeline with 64 features")
    if not np.array_equal(model.classes_, DIGITS):
        raise ValueError("model must support all ten digit classes 0 through 9")
    return model


def predict_pixels(model, pixels):
    features = validate_pixels(pixels)
    digit = int(model.predict(features)[0])
    probabilities = model.predict_proba(features)[0]
    return {
        "predicted_digit": digit,
        "probabilities": {str(int(c)): float(p) for c, p in zip(model.classes_, probabilities)},
    }
