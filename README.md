# Handwritten digit recognition — Set C

Complete, reproducible implementation of all six tasks in the supplied candidate assignment, plus the optional FastAPI endpoint. Run locally on CPU; no credentials or downloaded dataset are needed. The dataset is bundled with scikit-learn.

## Quick start

Use **Python 3.10 or later** (tested with Python 3.12 on Windows), a terminal, and approximately 500 MB of free space for the environment. Internet is needed once to install packages. Run these commands from the project folder.

Windows PowerShell (activation is unnecessary):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe predict.py examples/digit_0.json
.\.venv\Scripts\python.exe -m pytest -q
```

macOS / Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python train.py
.venv/bin/python predict.py examples/digit_0.json
.venv/bin/python -m pytest -q
```

The submission already includes `artifacts/model.joblib`, so prediction also works after dependency installation without rerunning training. Only load joblib files from trusted sources. Use the pinned scikit-learn version when loading the supplied model; persistence compatibility across different versions is not guaranteed.

`requirements.txt` pins direct dependencies. `requirements-lock.txt` records the full environment used for the submitted run (Windows / Python 3.12); use `python -m pip install -r requirements-lock.txt` to reproduce that exact package set on the same platform. Runtime timings can vary by machine. Training uses one numerical-library thread for consistent, modest CPU use.

## What the code does

1. Loads `sklearn.datasets.load_digits()`: 1,797 grayscale images, each 8 × 8, with labels 0–9. Row-major flattening produces 64 features: `features[8*r+c] = pixels[r][c]`. Valid source intensities are integers from **0 to 16**, with zero background and brighter strokes.
2. Makes the required 80/20 stratified split using `random_state=42`: 1,437 training images and 360 held-out images. Saves original dataset row indices and five CV folds for inspection.
3. Creates ten training-image examples, class-frequency charts and a training-pixel histogram. No test images or test pixel statistics inform development.
4. Compares the required Dummy, KNN and Logistic Regression models using `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on training rows. Fitted preprocessing stays inside each pipeline and is relearned inside each fold.
5. Selects the highest mean CV macro F1; mean accuracy and then alphabetical model name break ties. Fixed model settings are declared before evaluation. KNN uses MinMaxScaler, five neighbors and distance weighting; Logistic Regression uses StandardScaler, C=1 and max_iter=3000. Dummy predicts the most frequent training class. No test-based tuning is performed.
6. Refits the winning pipeline on training rows only, evaluates on held-out rows, saves the complete pipeline, and checks that deserialization preserves predictions and probabilities exactly. Reports accuracy, macro precision/recall/F1, per-class metrics, a labeled 10 × 10 confusion matrix and all misclassified test images.

Read **[artifacts/results.md](artifacts/results.md)** for the measured CV comparison, runtime and interpretability discussion, final metrics, error patterns and image galleries. This report is regenerated from actual results on every training run. **[PLAN.md](PLAN.md)** records the implementation plan.

## Task 1 results — Data exploration

### Dataset and feature representation

The dataset was loaded with `sklearn.datasets.load_digits()`. The exploration produced the following results:

| Property | Result |
|---|---|
| Images | 1,797 |
| Image dimensions | 8 × 8 grayscale pixels |
| Image array shape | `(1797, 8, 8)` |
| Feature array shape | `(1797, 64)` |
| Label array shape | `(1797,)` |
| Classes | Ten digits: 0 through 9 |
| Valid pixel intensities | Integers from **0 to 16**, inclusive |
| Missing values in training features | 0 |

Each image has `8 × 8 = 64` pixels. Flattening the image row by row converts it into one training row with 64 features, preserving every pixel value: `features[8*r+c] = image[r][c]`. Across the dataset, `digits.images.reshape(-1, 64)` equals `digits.data`.

### Ten example images

The figure below shows one training image for each class, covering all digits from 0 to 9. Different stroke shapes, widths and alignments are visible even at this low resolution. The gallery uses reversed grayscale for readability, displaying dark strokes on a light background; the underlying pixel values remain unchanged.

![Task 1: ten handwritten digit examples, one per class from 0 through 9](artifacts/figures/example_digits.png)

### Class frequencies

The dataset is approximately balanced: the least frequent digit is **8 (174 images)** and the most frequent is **3 (183 images)**. The graph shows the class counts after the required stratified split, which preserves similar class proportions in training and test data.

![Task 1: class-frequency graph for the stratified training and test partitions](artifacts/figures/class_frequencies.png)

| Digit | All images | Training images | Test images |
|---|---:|---:|---:|
| 0 | 178 | 142 | 36 |
| 1 | 182 | 146 | 36 |
| 2 | 177 | 142 | 35 |
| 3 | 183 | 146 | 37 |
| 4 | 181 | 145 | 36 |
| 5 | 182 | 145 | 37 |
| 6 | 181 | 145 | 36 |
| 7 | 179 | 143 | 36 |
| 8 | 174 | 139 | 35 |
| 9 | 180 | 144 | 36 |
| **Total** | **1,797** | **1,437** | **360** |

### Pixel intensity distribution

The histogram below uses only the **91,968 training pixels** (`1,437 × 64`). Observed intensities span the full valid range of **0–16**: zero represents the dark background and 16 represents the brightest stroke intensity in the source data. There are **44,931 zero-valued pixels (48.86%)**, so background pixels dominate the distribution. Intensity 16 occurs **8,390 times (9.12%)**; intermediate intensities represent varying stroke brightness and boundaries.

![Task 1: training pixel-intensity histogram for values 0 through 16](artifacts/figures/pixel_intensities.png)

These results show similar class representation and a large proportion of background pixels. Example images and pixel statistics come from the training partition; full label counts are included for class-frequency reporting and stratification. Exact values are saved in [dataset_summary.json](artifacts/dataset_summary.json) and [class_frequencies.csv](artifacts/class_frequencies.csv).

## Submitted results

| Model | Mean CV accuracy | Mean CV macro F1 |
|---|---:|---:|
| Dummy | 0.100905 | 0.018331 |
| KNN (selected) | 0.987466 | 0.987452 |
| Logistic Regression | 0.967995 | 0.967880 |

On the 360 held-out images, KNN achieved **98.33% accuracy** (354 correct, 6 errors), macro precision **0.983449**, macro recall **0.983095**, and macro F1 **0.983046**. The repeated directed confusion was **8 → 1**, occurring twice; compressed loop shapes may resemble a central vertical stroke. One such error received probability 1.0, illustrating why neighbor-vote probabilities are not guarantees. All six errors are shown in the results report. These numbers describe the supplied run; CV score variability and measured timings are included in that report.

## Predict a new matrix

Put one 8 × 8 numeric matrix in a JSON file, following [examples/digit_0.json](examples/digit_0.json), then run:

```powershell
.\.venv\Scripts\python.exe predict.py examples/digit_0.json
# Optional alternative trained pipeline:
.\.venv\Scripts\python.exe predict.py examples/digit_0.json --model artifacts/model.joblib
```

Output is JSON with `predicted_digit` and `probabilities` keyed by all ten digit labels. Probabilities sum to one within numerical precision. The supplied input is a training example of zero; its provenance is in `examples/metadata.json`, so it is a format demonstration rather than an independent accuracy measurement.

Input must have exactly eight rows of eight numbers, all finite and in [0,16]. Fractional values are accepted. Flat 64-element arrays, ragged matrices, strings, booleans, null, NaN, infinity and out-of-range values are rejected. The CLI reports invalid input on stderr and exits with code 2. A valid blank matrix still receives a digit: validation checks format, not whether an image contains handwriting.

## Optional bonus: FastAPI

Start the server from the project folder:

```powershell
.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
```

In another PowerShell terminal:

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/predict -Method Post -ContentType 'application/json' -InFile examples/api_request.json
Invoke-RestMethod -Uri http://127.0.0.1:8000/health
```

Or use curl on any platform:

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" --data-binary @examples/api_request.json
```

The API accepts `{"pixels": [[...], ...]}` and returns the same prediction schema as the CLI. Invalid requests return HTTP 422, including extra fields. `/docs` provides interactive OpenAPI documentation. The pipeline loads once during startup; missing models fail startup with an instruction to run training. Set the `DIGITS_MODEL_PATH` environment variable to use another trusted pipeline. The included server is intended for a local demonstration.

## Files and reproducibility

| File | Purpose |
|---|---|
| `train.py` | Exploration, CV comparison, final evaluation, figures and serialization |
| `digits_model.py` | Fixed pipelines, split function, input validation and shared inference |
| `predict.py` | JSON matrix prediction CLI |
| `api.py` | Bonus `/predict` and `/health` endpoints |
| `tests/test_solution.py` | Behavioral tests for split/fold separation, persisted preprocessing, metrics, validation, CLI and API |
| `artifacts/model.joblib` | Complete fitted preprocessing + classifier pipeline |
| `artifacts/cv_comparison.csv`, `cv_fold_scores.csv` | Mean/SD and individual fold metrics and timings |
| `artifacts/metrics.json`, `classification_report.json` | Final aggregate and per-class held-out metrics |
| `artifacts/confusion_matrix.csv` | Labeled true-row / predicted-column 10 × 10 counts |
| `artifacts/test_predictions.csv`, `error_analysis.json` | Predictions with original row IDs and directed error counts |
| `artifacts/split_indices.json`, `run_metadata.json` | Auditable folds, split, parameters, versions and hashes |
| `artifacts/dataset_summary.json`, `class_frequencies.csv` | Exploration statistics |
| `artifacts/figures/` | Five required exploration/evaluation figures |
| `artifacts/results.md` | Generated results and reasoning discussion |
| `examples/` | Valid CLI input, API request and provenance |
| `requirements.txt`, `requirements-lock.txt` | Pinned direct dependencies and the tested full environment |
| `verification.json` | Submission verification results |
| `verify_submission.py` | Repeat tests, reproduce scores in a temporary directory and exercise a real HTTP server |
| `package_submission.py` | Build a clean ZIP, verify required entries, and write a SHA-256 manifest |

`python train.py --output-dir path/to/run` writes a separate artifact directory for verification; the shared example files are deterministically regenerated. `python verify_submission.py` runs the full verification procedure, recording its results and logs. It repeats the same fixed experiment to check that split indices, predictions, final metrics and CV scores match exactly; timings are excluded. It also starts a temporary local server, checks valid and invalid HTTP requests, and stops the server. `python package_submission.py` then creates `submission.zip` with code, documentation, tests, examples and artifacts. It excludes the virtual environment, caches, the source assignment PDF and the ZIP itself. `MANIFEST.json` in the archive contains SHA-256 hashes for the packaged files.

## Special reasoning: why phone-camera photos do not work directly

A camera photo has arbitrary dimensions, RGB color, lighting, background, angle and perspective. This model expects 64 values representing one centered 8 × 8 grayscale digit, with the same intensity scale and foreground polarity as the training set. Feeding raw camera pixels is both a shape mismatch and a distribution mismatch.

A separate image-processing workflow would need digit detection/cropping, perspective correction, grayscale conversion, foreground/background handling, contrast normalization, centering, aspect-ratio-preserving resizing and conversion to [0,16]. Even then, resizing alone does not establish compatibility: validate on representative camera images and consider collecting matching training data.

## Limitations and explanation notes

This is a small curated dataset and a single stratified random split; it does not establish performance for new writers or phone images. KNN stores training examples and becomes slower as the training set grows. Logistic Regression gives interpretable pixel coefficients but linear decision boundaries can miss complex handwriting variations. Predicted probabilities are not calibrated confidence guarantees. There is no rejection class for non-digit inputs. Macro metrics weight all digits equally; the baseline's undefined class precisions are explicitly treated as zero.

Explain the distinction between **CV for selection**, **refitting on the training partition**, and **test evaluation for the final estimate**. Review the actual misclassifications in the generated report before presenting the solution. Loop closure, missing strokes, alignment and slant are hypotheses to investigate, not proven causes from a few images.

## Sources

- Assignment: `Set_C_Handwritten_Digits_Candidate_Assignment.pdf`, supplied by the user.
- Official dataset documentation: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html
- Leakage and pipeline guidance: https://scikit-learn.org/stable/common_pitfalls.html
- Model documentation: https://scikit-learn.org/stable/modules/neighbors.html and https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression
- Persistence guidance: https://scikit-learn.org/stable/model_persistence.html
- API framework: https://fastapi.tiangolo.com/

