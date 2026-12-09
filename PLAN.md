# Assignment implementation plan

1. Read all requirements and verify the official dataset documentation.
2. Create a Python environment with pinned dependencies.
3. Split the original dataset indices into stratified 80/20 partitions using seed 42.
4. Explore training images, class frequencies and pixel intensities; explain flattening and the [0, 16] range.
5. Compare fixed Dummy, KNN and Logistic Regression pipelines with identical shuffled five-fold stratified CV on training rows. Fit preprocessing separately within each fold.
6. Choose by mean validation macro F1 (accuracy breaks ties), refit on training rows, and evaluate once on held-out test rows.
7. Save the complete pipeline, fold scores, metrics, split indices, predictions, labeled confusion matrix and all misclassified images. Generate a factual results discussion from this run.
8. Provide validated JSON matrix inference and a bonus FastAPI endpoint sharing the same inference functions.
9. Test split integrity, pipeline persistence, probability outputs, malformed inputs, CLI and API behavior; inspect generated figures.
10. Document exact commands, measured results, limitations, camera-photo incompatibility and sources. Package a clean submission ZIP and verify its contents.

The held-out test results must not be used to revise model settings. No GPU, external dataset or paid service is needed.

## Completion record

All ten steps are complete. The selected KNN achieved 354/360 correct held-out predictions (98.33% accuracy; macro F1 0.983046). All six misclassified images are included. The CLI and optional API use the same strict input validation and persisted pipeline.

Verification passed: 24 tests; no broken dependency requirements; an independent repeat with exactly matching split indices, CV scores, predictions and final metrics; and a real HTTP server returning 200 for valid predictions and 422 for invalid inputs. All five figures were visually inspected. Test logs retain one upstream Starlette/AnyIO deprecation warning; no test failed.

The delivery is `submission.zip`, with required-file checks, archive integrity checks and a SHA-256 file manifest. Recreate it with `python package_submission.py` after running `python verify_submission.py`.
