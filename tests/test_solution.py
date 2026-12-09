"""Behavioral checks for the submitted model, split, CLI and bonus API."""

import csv
import json
from pathlib import Path
import subprocess
import sys

from fastapi.testclient import TestClient
import numpy as np
import pytest
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline

from api import create_app
from digits_model import DEFAULT_MODEL, load_model, predict_pixels, ROOT, validate_pixels


@pytest.fixture(scope="module")
def model():
    return load_model()


@pytest.fixture(scope="module")
def pixels():
    return json.loads((ROOT / "examples" / "digit_0.json").read_text())


def test_split_and_cv_have_no_test_leakage(model):
    data = load_digits()
    split = json.loads((ROOT / "artifacts" / "split_indices.json").read_text())
    train, test = set(split["train"]), set(split["test"])
    assert (len(train), len(test)) == (1437, 360)
    assert train.isdisjoint(test)
    assert train | test == set(range(1797))
    validation_ids = []
    for fold in split["cv_folds"]:
        a, b = set(fold["train"]), set(fold["validation"])
        assert a.isdisjoint(b)
        assert a | b == train
        assert (a | b).isdisjoint(test)
        assert set(data.target[list(b)]) == set(range(10))
        validation_ids.extend(b)
    assert len(validation_ids) == len(set(validation_ids)) == len(train)
    for ids in [split["train"], split["test"]]:
        proportions = np.bincount(data.target[ids], minlength=10) / len(ids)
        np.testing.assert_allclose(proportions, np.bincount(data.target) / len(data.target), atol=0.003)
    assert isinstance(model, Pipeline)
    scaler = model.named_steps["scaler"]
    assert scaler.n_samples_seen_ == 1437
    training = data.data[split["train"]]
    if hasattr(scaler, "data_min_"):
        np.testing.assert_array_equal(scaler.data_min_, training.min(axis=0))
        np.testing.assert_array_equal(scaler.data_max_, training.max(axis=0))
    else:
        np.testing.assert_allclose(scaler.mean_, training.mean(axis=0))


def test_saved_metrics_match_predictions_and_cv_selection():
    out = ROOT / "artifacts"
    metrics = json.loads((out / "metrics.json").read_text())
    with (out / "test_predictions.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    actual, predicted = [int(r["actual"]) for r in rows], [int(r["predicted"]) for r in rows]
    assert metrics["accuracy"] == pytest.approx(accuracy_score(actual, predicted))
    assert metrics["f1_macro"] == pytest.approx(f1_score(actual, predicted, average="macro"))
    with (out / "cv_comparison.csv").open(newline="") as handle:
        comparison = list(csv.DictReader(handle))
    winner = sorted(comparison, key=lambda r: (-float(r["f1_macro_mean"]), -float(r["accuracy_mean"]), r["model"]))[0]
    assert winner["model"] == metrics["selected_model"]
    with (out / "confusion_matrix.csv").open(newline="") as handle:
        cm = list(csv.DictReader(handle))
    assert len(cm) == 10
    assert sum(int(row[f"predicted_{d}"]) for row in cm for d in range(10)) == 360


def test_valid_prediction_probabilities_and_flattening(model, pixels):
    output = predict_pixels(model, pixels)
    assert output["predicted_digit"] == 0
    assert set(output["probabilities"]) == {str(i) for i in range(10)}
    values = list(output["probabilities"].values())
    assert all(0 <= p <= 1 for p in values)
    assert sum(values) == pytest.approx(1.0)
    matrix = np.arange(64).reshape(8, 8) / 4
    np.testing.assert_array_equal(validate_pixels(matrix), matrix.reshape(1, 64))


def invalid_matrices():
    cases = [[], None, {}, [0] * 64, [[0] * 8] * 7, [[0] * 7] * 8, [[0] * 8] * 7 + [[0]]]
    for bad_pixel in [-1, 17, float("nan"), float("inf"), True, "3", None, 10**1000]:
        grid = [[0] * 8 for _ in range(8)]
        grid[2][3] = bad_pixel
        cases.append(grid)
    return cases


@pytest.mark.parametrize("invalid", invalid_matrices())
def test_reject_invalid_matrix(invalid):
    with pytest.raises(ValueError):
        validate_pixels(invalid)


def test_missing_model_has_actionable_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="train.py"):
        load_model(tmp_path / "absent.joblib")


def test_cli_valid_from_different_directory(tmp_path, pixels, model):
    result = subprocess.run([sys.executable, str(ROOT / "predict.py"),
                             str(ROOT / "examples" / "digit_0.json")],
                            cwd=tmp_path, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == predict_pixels(model, pixels)


@pytest.mark.parametrize("content", ["not json", "[[17]]", "null"])
def test_cli_invalid_input(tmp_path, content):
    input_path = tmp_path / "bad.json"
    input_path.write_text(content)
    result = subprocess.run([sys.executable, str(ROOT / "predict.py"), str(input_path)],
                            capture_output=True, text=True, check=False)
    assert result.returncode == 2
    assert "Prediction failed:" in result.stderr
    assert not result.stdout


def test_api_valid_and_invalid_requests(pixels, model):
    with TestClient(create_app(DEFAULT_MODEL)) as client:
        assert client.get("/health").json() == {"status": "ok", "model_loaded": True}
        result = client.post("/predict", json={"pixels": pixels})
        assert result.status_code == 200
        assert result.json() == predict_pixels(model, pixels)
        bad = [[0] * 8 for _ in range(8)]
        bad[0][0] = 17
        for body in [{}, {"pixels": [[0]]}, {"pixels": bad}, {"pixels": pixels, "extra": 1}]:
            assert client.post("/predict", json=body).status_code == 422
        bad[0][0] = True
        assert client.post("/predict", json={"pixels": bad}).status_code == 422
        for nonfinite in [float("nan"), float("inf"), float("-inf")]:
            bad[0][0] = nonfinite
            # Raw body exercises nonstandard NaN/Infinity tokens without client-side rejection.
            response = client.post("/predict", content=json.dumps({"pixels": bad}),
                                   headers={"Content-Type": "application/json"})
            assert response.status_code == 422
            assert response.json()["detail"]
        assert client.post("/predict", content="{broken", headers={"Content-Type": "application/json"}).status_code == 422
