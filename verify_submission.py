"""Run tests, reproduce scores, and smoke-test a real local HTTP server."""

from datetime import datetime, timezone
import csv
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from digits_model import ROOT


def run_logged(command, filename):
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    (ROOT / "artifacts" / filename).write_text(result.stdout + result.stderr, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(f"Command failed: {command}\n{result.stdout}\n{result.stderr}")
    return result.stdout


def http_smoke():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    base_url = f"http://127.0.0.1:{port}"
    environment = os.environ.copy()
    environment.pop("DIGITS_MODEL_PATH", None)
    with (ROOT / "artifacts" / "verification_server.txt").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "api:app", "--host", "127.0.0.1", "--port", str(port)],
            cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=environment,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            deadline = time.monotonic() + 30
            while True:
                if process.poll() is not None:
                    raise RuntimeError("API server exited before readiness; see verification_server.txt")
                try:
                    with urlopen(base_url + "/health", timeout=1) as response:
                        health = json.load(response)
                    break
                except (URLError, TimeoutError):
                    if time.monotonic() >= deadline:
                        raise RuntimeError("API did not become ready in 30 seconds")
                    time.sleep(0.2)
            assert health == {"status": "ok", "model_loaded": True}
            payload = (ROOT / "examples" / "api_request.json").read_bytes()
            request = Request(base_url + "/predict", data=payload, headers={"Content-Type": "application/json"})
            with urlopen(request, timeout=10) as response:
                assert response.status == 200
                prediction = json.load(response)
            assert prediction["predicted_digit"] == 0
            assert abs(sum(prediction["probabilities"].values()) - 1) < 1e-12
            bad_request = Request(base_url + "/predict", data=b'{"pixels": [[99]]}',
                                  headers={"Content-Type": "application/json"})
            try:
                urlopen(bad_request, timeout=10)
            except HTTPError as exc:
                assert exc.code == 422
                exc.close()
            else:
                raise AssertionError("Invalid HTTP input was accepted")
            return {"health_status": 200, "prediction_status": 200, "invalid_input_status": 422,
                    "prediction": prediction}
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)


def main():
    artifact_dir = ROOT / "artifacts"
    artifact_dir.mkdir(exist_ok=True)
    # Invalidate old success records immediately so a failed verification cannot be packaged.
    record_path = ROOT / "verification.json"
    record_path.write_text('{"status": "running"}\n', encoding="utf-8")
    print("Checking installed dependencies and behavioral tests...", flush=True)
    dependency_output = run_logged([sys.executable, "-m", "pip", "check"], "verification_dependencies.txt")
    test_output = run_logged([sys.executable, "-m", "pytest", "-q"], "verification_tests.txt")
    print(test_output, flush=True)
    print("Reproducing the unchanged experiment in an isolated temporary output directory...", flush=True)
    with tempfile.TemporaryDirectory(prefix=".verification-", dir=ROOT) as scratch:
        scratch_path = Path(scratch).resolve()
        # Check the absolute cleanup target before the context manager removes it recursively.
        assert scratch_path.parent == ROOT.resolve() and scratch_path.name.startswith(".verification-")
        run_logged([sys.executable, "train.py", "--output-dir", str(scratch_path)], "verification_training.txt")
        original = json.loads((artifact_dir / "metrics.json").read_text())
        repeated = json.loads((scratch_path / "metrics.json").read_text())
        stable_metrics = ["selected_model", "selection_metric", "accuracy", "precision_macro", "recall_macro",
                          "f1_macro", "test_samples", "errors"]
        for key in stable_metrics:
            assert original[key] == repeated[key], key
        stable_files = ["split_indices.json", "test_predictions.csv", "confusion_matrix.csv",
                        "classification_report.json", "dataset_summary.json", "error_analysis.json"]
        for filename in stable_files:
            assert (artifact_dir / filename).read_bytes() == (scratch_path / filename).read_bytes(), filename
        def scores(path):
            with path.open(newline="") as handle:
                return [{key: value for key, value in row.items() if "time" not in key and "wall" not in key}
                        for row in csv.DictReader(handle)]
        for filename in ["cv_comparison.csv", "cv_fold_scores.csv"]:
            assert scores(artifact_dir / filename) == scores(scratch_path / filename), filename
    print("Checking an actual HTTP server...", flush=True)
    http_result = http_smoke()
    record = {
        "status": "passed", "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "dependency_check": dependency_output.strip(), "pytest_summary": test_output.strip(),
        "reproducibility": {"passed": True, "exact_matching_metrics": stable_metrics,
                            "exact_matching_files": stable_files,
                            "all_cv_scores_match": True,
                            "note": "Repeated the identical fixed experiment; runtime timings are intentionally excluded."},
        "http_smoke": http_result,
    }
    record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print("Verification passed. Run python package_submission.py to create the ZIP.", flush=True)


if __name__ == "__main__":
    main()
