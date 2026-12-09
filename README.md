# Handwritten digit recognition — Set C

Complete, reproducible implementation of all six tasks in the supplied candidate assignment, plus the optional FastAPI endpoint. Run locally on CPU; no credentials or downloaded dataset are needed. The dataset is bundled with scikit-learn.

## Quick start

Use **Python 3.10 or later** (tested with Python 3.12 on Windows), a terminal, and approximately 500 MB of free space for the environment. Internet is needed once to install packages. Run these commands from the project folder.

Windows PowerShell (activation is unnecessary):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe create_report_figures.py
.\.venv\Scripts\python.exe predict.py examples/digit_0.json
.\.venv\Scripts\python.exe -m pytest -q
```

macOS / Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python train.py
.venv/bin/python create_report_figures.py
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

## Task 2 results — Preprocessing and split

The 64-feature rows were split using `train_test_split(test_size=0.2, stratify=y, random_state=42)`. The observed counts are 1,437 training rows and 360 held-out rows; the small difference from exact 80/20 percentages comes from rounding to whole images. The Task 1 class-frequency table shows that class proportions remain similar across both partitions.

![Task 2: stratified training and held-out test split](artifacts/figures/split_overview.png)

| Check | Result |
|---|---|
| Training feature shape | `(1437, 64)` |
| Held-out feature shape | `(360, 64)` |
| Training/test row overlap | **0 rows** |
| Cross-validation | Five stratified folds within training rows only |
| Fold sizes | Three validation folds of 287 rows and two of 288 rows |
| Validation coverage | Every training row appears in a validation fold exactly once |
| KNN preprocessing | `MinMaxScaler()` inside its pipeline |
| Logistic Regression preprocessing | `StandardScaler()` inside its pipeline |
| Dummy preprocessing | None required for the most-frequent-class baseline |

Each cross-validation fit learns its scaler from that fold's training rows. After selection, the final scaler is fitted on the 1,437 training rows. Tests verified training/test separation, fold separation and the saved scaler's training statistics. The held-out images are excluded from fitting and model selection. Original row IDs and folds are saved in [split_indices.json](artifacts/split_indices.json).

## Task 3 results — Model development and cross-validation

All three required models were evaluated using `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on the same training folds. Settings were fixed before evaluation: Dummy predicts the most frequent class; KNN uses five neighbors and inverse-distance weighting; Logistic Regression uses `C=1.0`, `max_iter=3000` and `random_state=42`.

| Model | CV accuracy ± SD | CV macro precision | CV macro recall | CV macro F1 ± SD |
|---|---:|---:|---:|---:|
| Dummy | 0.100905 ± 0.000172 | 0.010090 | 0.100000 | 0.018331 ± 0.000028 |
| **KNN** | **0.987466 ± 0.007510** | **0.987954** | **0.987412** | **0.987452 ± 0.007447** |
| Logistic Regression | 0.967995 ± 0.007405 | 0.969130 | 0.967965 | 0.967880 ± 0.007276 |

![Task 3: mean five-fold accuracy and macro F1 with fold standard-deviation error bars](artifacts/figures/cv_comparison.png)

KNN was selected because it achieved the highest mean CV macro F1 (**0.987452**). Mean accuracy is the first tie-breaker, followed by model name. The error bars show variation across folds, not confidence intervals. No held-out test score was used to choose the model.

### Runtime and interpretability

| Model | Mean fit per fold (seconds) | Mean scoring per fold (seconds) | Total five-fold CV (seconds) | Interpretation |
|---|---:|---:|---:|---|
| Dummy | 0.001000 | 0.006659 | 0.0435 | A simple majority-label reference; ignores pixel values |
| KNN | 0.002116 | 0.466698 | 2.3507 | Nearby stored training examples explain a prediction locally; distance calculations increase inference cost |
| Logistic Regression | 0.024251 | 0.007574 | 0.1615 | Class coefficients describe pixel contributions; correlated pixels complicate attribution |

![Task 3: recorded cross-validation runtime and mean fit/scoring times](artifacts/figures/cv_runtime.png)

These timings describe the recorded machine and include all scoring functions and associated overhead. KNN is quick to fit because it mainly stores examples, but scoring is more expensive than for the linear model. Exact aggregate and individual-fold values are in [cv_comparison.csv](artifacts/cv_comparison.csv) and [cv_fold_scores.csv](artifacts/cv_fold_scores.csv).

## Task 4 results — Evaluation and error analysis

The selected KNN pipeline was refitted on the training partition and evaluated on **360 held-out images**. It classified **354 correctly** and made **6 errors**.

| Held-out metric | Result |
|---|---:|
| Accuracy | **0.983333 (98.33%)** |
| Macro precision | **0.983449** |
| Macro recall | **0.983095** |
| Macro F1 | **0.983046** |

![Task 4: held-out accuracy and macro precision, recall and F1](artifacts/figures/test_metrics.png)

Macro averages give each digit equal weight. Undefined precision is set to zero. Aggregate values are saved in [metrics.json](artifacts/metrics.json); digit-level scores and support are in [classification_report.json](artifacts/classification_report.json).

### Labeled 10 × 10 confusion matrix

Rows represent actual labels and columns represent predicted labels, both ordered 0 through 9. Correct predictions lie on the diagonal. Digit 8 had the lowest recall: **32 of 35** were correct (**91.43%**).

![Task 4: labeled 10 by 10 held-out confusion matrix](artifacts/figures/confusion_matrix.png)

The complete numerical matrix is available in [confusion_matrix.csv](artifacts/confusion_matrix.csv).

### All six misclassified test images

Each image below includes the actual digit, predicted digit, original dataset row and predicted-class probability. All six available errors are shown, exceeding the assignment's minimum of five when available.

![Task 4: all six misclassified test digit images with actual and predicted labels](artifacts/figures/misclassified_digits.png)

| Actual → predicted | Errors | Possible visual explanation |
|---|---:|---|
| **8 → 1** | **2** | Compressed or filled-in loops emphasize a central vertical stroke |
| 6 → 8 | 1 | Upper strokes may resemble an additional loop at low resolution |
| 8 → 7 | 1 | Uneven or weak loop detail may resemble a top bar and descending stroke |
| 9 → 4 | 1 | An atypical upper loop and connecting stroke may resemble a 4 |
| 9 → 8 | 1 | A curved lower stroke may resemble a second loop |

The recurring directed confusion is **8 → 1** at rows **1553** and **129**. One of these errors received predicted probability **1.0**, demonstrating that unanimous neighbor votes can still be wrong. Shape explanations are hypotheses from inspecting these examples, not proven causes. Stroke width, slant and alignment also affect pixel distances. Test errors were analyzed after selection and were not used to change the model. Every prediction and error is recorded in [test_predictions.csv](artifacts/test_predictions.csv) and [error_analysis.json](artifacts/error_analysis.json).

## Task 5 results — Model serialization and inference

The complete fitted `MinMaxScaler → KNeighborsClassifier` pipeline was saved with `joblib` to [model.joblib](artifacts/model.joblib). The training workflow reloaded the saved file and verified that predictions and probabilities matched the in-memory pipeline exactly. The saved scaler was fitted on **1,437 training rows**, and the pipeline expects **64 features**.

### Example input image and probability graph

The supplied JSON matrix represents digit **0**, from original dataset row **825** in the training partition. The saved model predicts **0** with class probability **1.0**. This is an inference-format demonstration using a training example, not an independent accuracy measurement.

![Task 5: sample 8 by 8 digit image and all ten predicted class probabilities](artifacts/figures/prediction_example.png)

The exact inference result is saved in [example_prediction.json](artifacts/example_prediction.json):

```json
{
  "predicted_digit": 0,
  "probabilities": {
    "0": 1.0,
    "1": 0.0,
    "2": 0.0,
    "3": 0.0,
    "4": 0.0,
    "5": 0.0,
    "6": 0.0,
    "7": 0.0,
    "8": 0.0,
    "9": 0.0
  }
}
```

### Predict a new matrix

Put one 8 × 8 numeric matrix in a JSON file, following [examples/digit_0.json](examples/digit_0.json), then run:

```powershell
.\.venv\Scripts\python.exe predict.py examples/digit_0.json
# Optional alternative trained pipeline:
.\.venv\Scripts\python.exe predict.py examples/digit_0.json --model artifacts/model.joblib
```

Output is JSON with `predicted_digit` and `probabilities` keyed by all ten digit labels. Probabilities sum to one within numerical precision. The supplied input is a training example of zero; its provenance is in `examples/metadata.json`, so it is a format demonstration rather than an independent accuracy measurement.

Input must have exactly eight rows of eight numbers, all finite and in [0,16]. Fractional values are accepted. Flat 64-element arrays, ragged matrices, strings, booleans, null, NaN, infinity and out-of-range values are rejected. The CLI reports invalid input on stderr and exits with code 2. A valid blank matrix still receives a digit: validation checks format, not whether an image contains handwriting.

| Inference check | Verified result |
|---|---|
| Valid example matrix | Predicted digit 0; ten class probabilities summing to 1 |
| CLI run from another working directory | Successful prediction using the default model path |
| Incorrect dimensions, invalid JSON or invalid values | Rejected with a clear error |
| Missing model file | Actionable error instructing the user to run training |
| Saved/reloaded pipeline | Predictions and probabilities preserved exactly |

## Task 6 results — README and reproducibility

This README includes the system requirements, dependency installation, exact training and prediction commands, dataset source, all task results, design decisions and limitations. The submission also includes pinned dependencies, a valid matrix example, automated tests and a clean ZIP packaging command.

| Reproducibility check | Recorded result | Evidence |
|---|---|---|
| Test suite | **24 passed**; one upstream Starlette/AnyIO deprecation warning | [Test log](artifacts/verification_tests.txt) |
| Installed dependencies | **No broken requirements found** | [Dependency log](artifacts/verification_dependencies.txt) |
| Independent repeat of the fixed experiment | Identical split indices, held-out predictions, final metrics and all CV scores | [Verification record](verification.json) |
| Pipeline serialization | Exact prediction and probability equality after reloading | [Run metadata](artifacts/run_metadata.json) |
| Example provenance | Dataset row 825, actual digit 0, training partition | [Example metadata](examples/metadata.json) |
| Archive integrity | ZIP entries and SHA-256 checks verified by the packaging script | [File manifest](MANIFEST.json) |

Runtime measurements are excluded from exact repeat comparisons because they vary by machine and system load. To repeat the checks and rebuild the delivery on Windows:

```powershell
.\.venv\Scripts\python.exe verify_submission.py
.\.venv\Scripts\python.exe create_report_figures.py
.\.venv\Scripts\python.exe package_submission.py
```

`create_report_figures.py` regenerates the split, CV-score, runtime, final-metric and inference-example figures from the saved artifacts and model, without retraining or changing model settings. The original exploration, confusion-matrix and misclassification figures are produced by `train.py`. See the file inventory below for every deliverable.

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

### Recorded API results

| Request | Result |
|---|---|
| `GET /health` | **HTTP 200**, `{"status": "ok", "model_loaded": true}` |
| `POST /predict` with `examples/api_request.json` | **HTTP 200**, predicted digit **0**, with ten probabilities |
| `POST /predict` with an invalid matrix | **HTTP 422**, validation error |

These results were checked against an actual temporary local HTTP server, which was stopped after verification. The tests also cover malformed JSON, extra fields, booleans and non-finite pixel values. See [verification.json](verification.json) and the [server log](artifacts/verification_server.txt).

## Files and reproducibility

| File | Purpose |
|---|---|
| `train.py` | Exploration, CV comparison, final evaluation, figures and serialization |
| `digits_model.py` | Fixed pipelines, split function, input validation and shared inference |
| `predict.py` | JSON matrix prediction CLI |
| `api.py` | Bonus `/predict` and `/health` endpoints |
| `create_report_figures.py` | Generate five additional README figures and the sample prediction result from saved artifacts |
| `tests/test_solution.py` | Behavioral tests for split/fold separation, persisted preprocessing, metrics, validation, CLI and API |
| `artifacts/model.joblib` | Complete fitted preprocessing + classifier pipeline |
| `artifacts/cv_comparison.csv`, `cv_fold_scores.csv` | Mean/SD and individual fold metrics and timings |
| `artifacts/metrics.json`, `classification_report.json` | Final aggregate and per-class held-out metrics |
| `artifacts/confusion_matrix.csv` | Labeled true-row / predicted-column 10 × 10 counts |
| `artifacts/test_predictions.csv`, `error_analysis.json` | Predictions with original row IDs and directed error counts |
| `artifacts/split_indices.json`, `run_metadata.json` | Auditable folds, split, parameters, versions and hashes |
| `artifacts/dataset_summary.json`, `class_frequencies.csv` | Exploration statistics |
| `artifacts/figures/` | Ten figures covering exploration, split, CV comparison/runtime, evaluation, errors and example inference |
| `artifacts/example_prediction.json` | Actual inference output for the supplied digit-zero matrix |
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

