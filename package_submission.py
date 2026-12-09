"""Build a clean, verifiable ZIP from an explicit submission allowlist."""

import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent
FILES = ["README.md", "PLAN.md", "requirements.txt", "requirements-lock.txt", "pytest.ini",
         "train.py", "digits_model.py", "predict.py", "api.py", "create_report_figures.py", "verify_submission.py",
         "package_submission.py", "verification.json"]
REQUIRED = ["artifacts/model.joblib", "artifacts/metrics.json", "artifacts/results.md",
            "artifacts/cv_comparison.csv", "artifacts/cv_fold_scores.csv",
            "artifacts/figures/example_digits.png", "artifacts/figures/class_frequencies.png",
            "artifacts/figures/pixel_intensities.png", "artifacts/figures/confusion_matrix.png",
            "artifacts/figures/misclassified_digits.png", "examples/digit_0.json",
            "examples/api_request.json", "tests/test_solution.py",
            "artifacts/figures/split_overview.png", "artifacts/figures/cv_comparison.png",
            "artifacts/figures/cv_runtime.png", "artifacts/figures/test_metrics.png",
            "artifacts/figures/prediction_example.png", "artifacts/example_prediction.json"]


def main():
    files = [ROOT / name for name in FILES]
    for directory in ("artifacts", "examples", "tests"):
        files.extend(p for p in (ROOT / directory).rglob("*") if p.is_file()
                     and "__pycache__" not in p.parts and p.suffix != ".pyc")
    missing = [name for name in FILES + REQUIRED if not (ROOT / name).is_file()]
    if missing:
        raise SystemExit("Cannot package; missing required files: " + ", ".join(missing))
    verification = json.loads((ROOT / "verification.json").read_text(encoding="utf-8"))
    if verification.get("status") != "passed":
        raise SystemExit("Cannot package; verification.json must record successful verification")
    files = sorted(set(files))
    hashes = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    manifest = ROOT / "MANIFEST.json"
    manifest.write_text(json.dumps({"algorithm": "sha256", "files": hashes}, indent=2) + "\n", encoding="utf-8", newline="\n")
    files.append(manifest)
    archive = ROOT / "submission.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as handle:
        for path in files:
            handle.write(path, arcname=path.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(archive) as handle:
        assert handle.testzip() is None
        for name, expected_hash in hashes.items():
            assert hashlib.sha256(handle.read(name)).hexdigest() == expected_hash, name
        assert set(REQUIRED).issubset(handle.namelist())
        assert not any(".venv" in n or "__pycache__" in n for n in handle.namelist())
    print(f"Created {archive} ({archive.stat().st_size:,} bytes; {len(files)} files)")
    print("Verified archive integrity, required entries and every manifest SHA-256 hash.")


if __name__ == "__main__":
    main()
