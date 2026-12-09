"""Reproduce the complete Set C experiment without consulting test scores for selection."""

import argparse
import csv
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import perf_counter
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import clone
from sklearn.datasets import load_digits
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    accuracy_score, classification_report, ConfusionMatrixDisplay, confusion_matrix,
    f1_score, make_scorer, precision_score, recall_score,
)
from sklearn.model_selection import cross_validate, StratifiedKFold
from threadpoolctl import threadpool_limits

from digits_model import build_models, DIGITS, ROOT, SEED, split_indices


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_figure(fig, path):
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def explore(dataset, train_ids, test_ids, out):
    """Use training images/intensities for exploratory choices; count all labels as required."""
    X, y = dataset.data, dataset.target
    images, labels = dataset.images[train_ids], y[train_ids]
    fig, axes = plt.subplots(2, 5, figsize=(10, 4.8), layout="constrained")
    for digit, ax in zip(DIGITS, axes.flat):
        ax.imshow(images[np.flatnonzero(labels == digit)[0]], cmap="gray_r", vmin=0, vmax=16)
        ax.set_title(f"Digit {digit}")
        ax.axis("off")
    fig.suptitle("One training example per digit | 8 x 8 pixels")
    save_figure(fig, out / "figures" / "example_digits.png")

    counts = [{"digit": int(d), "all": int(np.sum(y == d)),
               "train": int(np.sum(labels == d)), "test": int(np.sum(y[test_ids] == d))}
              for d in DIGITS]
    write_csv(out / "class_frequencies.csv", counts)
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    ax.bar(DIGITS - 0.2, [r["train"] for r in counts], width=0.4, label="Train (1,437)", color="#2463a6")
    ax.bar(DIGITS + 0.2, [r["test"] for r in counts], width=0.4, label="Test (360)", color="#e99b36")
    ax.set(xticks=DIGITS, xlabel="Digit class", ylabel="Image count", title="Stratified class frequencies")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=2, frameon=False)
    save_figure(fig, out / "figures" / "class_frequencies.png")

    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    frequencies, _, _ = ax.hist(X[train_ids].ravel(), bins=np.arange(-0.5, 17.5), color="#2463a6", rwidth=0.85)
    ax.set(xticks=np.arange(17), xlabel="Pixel intensity (0 = dark; 16 = light)",
           ylabel="Number of pixels", title="Training pixel intensity distribution")
    save_figure(fig, out / "figures" / "pixel_intensities.png")
    summary = {
        "dataset": "sklearn.datasets.load_digits", "samples": len(y),
        "image_shape": [8, 8], "features": X.shape[1], "classes": DIGITS.tolist(),
        "valid_pixel_range": [0, 16], "train_samples": len(train_ids), "test_samples": len(test_ids),
        "training_pixel_min": float(X[train_ids].min()), "training_pixel_max": float(X[train_ids].max()),
        "training_zero_pixel_fraction": float(np.mean(X[train_ids] == 0)),
        "missing_training_values": int(np.isnan(X[train_ids]).sum()),
        "training_pixel_counts_0_to_16": frequencies.astype(int).tolist(),
        "flattening": "row-major: feature index = 8 * row + column; images.reshape(n, 64) equals data",
        "exploration_scope": "Training images and pixel intensities; full labels only for required class counts and stratification.",
    }
    write_json(out / "dataset_summary.json", summary)
    return summary


def make_error_figure(images, y_test, predictions, probabilities, test_ids, out):
    errors = np.flatnonzero(y_test != predictions)
    # Render every error; if fewer than five exist, show all available errors.
    ncols = min(3, max(1, len(errors)))
    nrows = max(1, int(np.ceil(len(errors) / ncols)))
    fig, axes = plt.subplots(nrows, ncols, squeeze=False, figsize=(3 * ncols, 3 * nrows), layout="constrained")
    for ax in axes.flat:
        ax.axis("off")
    for position, ax in zip(errors, axes.flat):
        ax.imshow(images[position], cmap="gray_r", vmin=0, vmax=16)
        ax.set_title(f"Actual {y_test[position]} / predicted {predictions[position]}\n"
                     f"row {test_ids[position]} | p={probabilities[position].max():.3f}", fontsize=10)
    if not len(errors):
        axes[0, 0].text(0.5, 0.5, "No misclassified test images", ha="center")
    fig.suptitle(f"Held-out errors: {len(errors)} / {len(y_test)} (all shown)")
    save_figure(fig, out / "figures" / "misclassified_digits.png")
    return errors


def write_results(out, summary, comparison, metrics, pairs, errors):
    lines = [
        "# Experiment results", "", "Generated by `python train.py`; values below come from this run.", "",
        "## Data exploration", "",
        f"The dataset has {summary['samples']:,} images and ten labels (0–9). Each 8 × 8 image is flattened "
        "row by row into 64 numerical features: feature 8r+c is pixel (r,c). Pixel values are integers "
        "between 0 and 16 inclusive; inference also accepts fractional intensities in this range.", "",
        f"Training contains {summary['train_samples']:,} images and test contains {summary['test_samples']}. "
        f"There are {summary['missing_training_values']} missing training values; "
        f"{summary['training_zero_pixel_fraction']:.1%} of training pixels are zero, reflecting the dark background. "
        "Class frequencies are similar, so there is no strong class imbalance. See class_frequencies.csv for exact counts.", "",
        "Image galleries use reversed grayscale (dark strokes on a light page) for readability; numeric pixel values are unchanged.", "",
        "![Examples](figures/example_digits.png)", "![Class frequencies](figures/class_frequencies.png)",
        "![Pixel distribution](figures/pixel_intensities.png)", "",
        "## Cross-validation and selection", "",
        "Split: test_size=0.2, stratify=y, random_state=42. Validation: StratifiedKFold(n_splits=5, "
        "shuffle=True, random_state=42). Only training rows enter CV; each fold learns its own preprocessing. "
        "Settings are fixed in build_models(), with no hyperparameter search. Selection maximizes mean CV macro F1, "
        "then mean CV accuracy, then uses the model name for a deterministic tie. Standard deviations are across five folds, not confidence intervals.", "",
        "| Model | CV accuracy ± SD | CV macro precision | CV macro recall | CV macro F1 ± SD | Mean fit seconds | Mean score seconds | Total CV seconds |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in comparison:
        lines.append(f"| {r['model']} | {r['accuracy_mean']:.4f} ± {r['accuracy_std']:.4f} | "
                     f"{r['precision_macro_mean']:.4f} | {r['recall_macro_mean']:.4f} | "
                     f"{r['f1_macro_mean']:.4f} ± {r['f1_macro_std']:.4f} | "
                     f"{r['fit_time_mean_seconds']:.6f} | {r['score_time_mean_seconds']:.6f} | {r['cv_wall_seconds']:.4f} |")
    lines += ["", f"Selected: **{metrics['selected_model']}** using CV alone. "
              "The winner is refitted on all 1,437 training rows; the 360 test rows remain excluded from fitting.", "",
              "Dummy always predicts the most frequent training label, establishing a minimal reference. "
              "KNN uses a MinMaxScaler and five neighbors with inverse-distance weighting: fitting mostly stores "
              "examples, inference computes distances, and nearest examples provide a local explanation. "
              "Logistic Regression uses StandardScaler and a regularized linear class score (C=1, max_iter=3000); "
              "coefficients can explain pixel contributions but correlated pixels complicate attribution. "
              "Scaling is learned inside each pipeline, including CV; MinMaxScaler can produce values outside [0,1] "
              "for previously unseen extremes, which is acceptable. Timings depend on hardware and include scorer overhead.", "",
              "## Final held-out evaluation", "",
              "| Metric | Value |", "|---|---:|"]
    for name in ("accuracy", "precision_macro", "recall_macro", "f1_macro"):
        lines.append(f"| {name} | {metrics[name]:.6f} |")
    lines += ["", "Macro metrics give every digit equal weight; undefined precision is set to zero. "
              "classification_report.json includes per-class precision, recall, F1 and support. "
              "The confusion matrix has true labels on rows and predictions on columns, ordered 0 through 9.", "",
              "![Confusion matrix](figures/confusion_matrix.png)", "", "## Error analysis", "",
              f"There are **{len(errors)}** misclassified held-out images; all are shown below. "
              "test_predictions.csv records every held-out prediction and its original dataset row ID.", "",
              "| Actual → predicted | Count |", "|---|---:|"]
    for pair in pairs:
        lines.append(f"| {pair['actual']} → {pair['predicted']} | {pair['count']} |")
    recurring = [p for p in pairs if p["count"] > 1]
    if recurring:
        text = ", ".join(f"{p['actual']} → {p['predicted']} ({p['count']} cases)" for p in recurring)
        lines += ["", f"Repeated directed confusions: {text}."]
    else:
        lines += ["", "No directed confusion repeats in this test set; the small sample does not establish a recurring pattern."]
    if any(p["actual"] == 8 and p["predicted"] == 1 for p in pairs):
        lines += ["", "For 8 → 1, narrow or filled-in loops can produce a strong central vertical stroke, "
                  "making the image closer to stored examples of 1 in pixel space. Inspect rows 1553 and 129 "
                  "in the error gallery in this run: their loop structure is compressed. This is a visual hypothesis. "
                  "Row 1553 also illustrates that unanimous neighbor votes (probability 1.0) can be wrong."]
    lines += ["", "At 8 × 8 resolution, loops can close or disappear and short connecting strokes can merge. "
              "Slant, stroke thickness and alignment also change pixel distances. These are plausible explanations "
              "for the displayed errors, not established causes; a few test errors cannot support strong general claims. "
              "A high predicted probability can accompany an incorrect result. Test errors were analyzed only after "
              "selection, and were not used to tune or retrain the submitted model.", "",
              "![Misclassified test images](figures/misclassified_digits.png)", "",
              "## Limits and phone-camera question", "",
              "A phone photograph has arbitrary size, RGB channels, illumination, background, rotation and perspective. "
              "The model expects one centered digit in 64 row-major grayscale features with background near 0, "
              "strokes toward 16, and the dataset's stroke geometry. A raw photograph therefore has incompatible "
              "dimensions and a different distribution. A separate validated preprocessing process would need "
              "digit isolation, perspective correction, grayscale conversion, polarity handling, contrast normalization, "
              "centering and aspect-ratio-preserving resizing to 8 × 8 followed by conversion to [0,16]. "
              "Resizing alone does not guarantee accuracy; realistic camera images require independent evaluation "
              "and likely additional training data.", "",
              "This is a small, curated dataset and one random split, without a writer-independent guarantee. "
              "Probabilities are uncalibrated class estimates, not certified confidence. Blank grids and non-digit "
              "patterns within the numeric format still receive a digit because no unknown class is trained. "
              "CV model selection introduces selection optimism; the final held-out score is the separate estimate. "
              "Reusing this test set to make further choices would invalidate that separation.", ""]
    (out / "results.md").write_text("\n".join(lines), encoding="utf-8")


def run(output_dir):
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "figures").mkdir(exist_ok=True)
    dataset = load_digits()
    X, y = dataset.data, dataset.target
    assert np.array_equal(dataset.images.reshape(-1, 64), X)
    train_ids, test_ids = split_indices(y)
    summary = explore(dataset, train_ids, test_ids, output_dir)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(cv.split(X[train_ids], y[train_ids]))
    write_json(output_dir / "split_indices.json", {
        "random_state": SEED, "test_size": 0.2, "train": train_ids.tolist(), "test": test_ids.tolist(),
        "cv_folds": [{"train": train_ids[a].tolist(), "validation": train_ids[b].tolist()} for a, b in folds],
    })
    scoring = {
        "accuracy": "accuracy",
        "precision_macro": make_scorer(precision_score, average="macro", zero_division=0),
        "recall_macro": make_scorer(recall_score, average="macro", zero_division=0),
        "f1_macro": make_scorer(f1_score, average="macro", zero_division=0),
    }
    models = build_models()
    comparison, fold_rows = [], []
    for name, pipeline in models.items():
        print(f"Cross-validating {name} on training data only...", flush=True)
        started = perf_counter()
        scores = cross_validate(pipeline, X[train_ids], y[train_ids], cv=folds,
                                scoring=scoring, n_jobs=1, error_score="raise")
        row = {"model": name, "cv_wall_seconds": perf_counter() - started}
        for metric in scoring:
            row[f"{metric}_mean"] = float(np.mean(scores[f"test_{metric}"]))
            row[f"{metric}_std"] = float(np.std(scores[f"test_{metric}"]))
        row["fit_time_mean_seconds"] = float(np.mean(scores["fit_time"]))
        row["score_time_mean_seconds"] = float(np.mean(scores["score_time"]))
        comparison.append(row)
        for i in range(5):
            fold_rows.append({"model": name, "fold": i + 1,
                              **{key: float(values[i]) for key, values in scores.items()}})
    write_csv(output_dir / "cv_comparison.csv", comparison)
    write_csv(output_dir / "cv_fold_scores.csv", fold_rows)
    winner = sorted(comparison, key=lambda r: (-r["f1_macro_mean"], -r["accuracy_mean"], r["model"]))[0]["model"]
    print(f"Selected {winner} by CV. Fitting on training rows and evaluating held-out rows once...", flush=True)
    model = clone(models[winner])
    started = perf_counter()
    model.fit(X[train_ids], y[train_ids])
    final_fit_seconds = perf_counter() - started
    started = perf_counter()
    predictions = model.predict(X[test_ids])
    probabilities = model.predict_proba(X[test_ids])
    predict_seconds = perf_counter() - started
    y_test = y[test_ids]
    metrics = {
        "selected_model": winner, "selection_metric": "mean CV macro F1",
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision_macro": float(precision_score(y_test, predictions, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_test, predictions, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_test, predictions, average="macro", zero_division=0)),
        "test_samples": len(test_ids), "errors": int(np.sum(predictions != y_test)),
        "final_fit_seconds": final_fit_seconds, "test_predict_and_proba_seconds": predict_seconds,
    }
    write_json(output_dir / "metrics.json", metrics)
    write_json(output_dir / "classification_report.json", classification_report(
        y_test, predictions, labels=DIGITS, output_dict=True, zero_division=0))
    cm = confusion_matrix(y_test, predictions, labels=DIGITS)
    write_csv(output_dir / "confusion_matrix.csv", [
        {"actual_digit": int(d), **{f"predicted_{p}": int(cm[d, p]) for p in DIGITS}} for d in DIGITS])
    fig, ax = plt.subplots(figsize=(8.5, 7.2), layout="constrained")
    ConfusionMatrixDisplay(cm, display_labels=DIGITS).plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(f"Held-out confusion matrix | {winner} | n={len(test_ids)}")
    save_figure(fig, output_dir / "figures" / "confusion_matrix.png")
    errors = make_error_figure(dataset.images[test_ids], y_test, predictions, probabilities, test_ids, output_dir)
    prediction_rows = [{"test_position": i, "dataset_row": int(test_ids[i]), "actual": int(y_test[i]),
                        "predicted": int(predictions[i]), "probability_of_prediction": float(probabilities[i].max())}
                       for i in range(len(test_ids))]
    write_csv(output_dir / "test_predictions.csv", prediction_rows)
    pairs = sorted([{"actual": int(a), "predicted": int(p), "count": int(cm[a, p])}
                    for a in DIGITS for p in DIGITS if a != p and cm[a, p]],
                   key=lambda r: (-r["count"], r["actual"], r["predicted"]))
    write_json(output_dir / "error_analysis.json", {
        "confusion_pairs": pairs, "misclassified": [prediction_rows[i] for i in errors],
        "note": "Post-evaluation hypotheses only; errors were not used to change model settings.",
    })
    model_path = output_dir / "model.joblib"
    joblib.dump(model, model_path, compress=3)
    reloaded = joblib.load(model_path)
    np.testing.assert_array_equal(reloaded.predict(X[test_ids]), predictions)
    np.testing.assert_allclose(reloaded.predict_proba(X[test_ids]), probabilities, rtol=0, atol=0)
    write_json(output_dir / "run_metadata.json", {
        "python": platform.python_version(), "platform": platform.platform(), "seed": SEED,
        "versions": {p: version(p) for p in ["numpy", "scipy", "scikit-learn", "matplotlib", "joblib", "fastapi"]},
        "model_parameters": {name: repr(model) for name, model in models.items()},
        "dataset_sha256": hashlib.sha256(X.tobytes() + y.tobytes()).hexdigest(),
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "serialized_predictions_verified": True, "thread_limit": 1,
        "dataset_source": "https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html",
    })
    examples = ROOT / "examples"
    examples.mkdir(exist_ok=True)
    example_id = int(train_ids[np.flatnonzero(y[train_ids] == 0)[0]])
    pixels = dataset.images[example_id].astype(int).tolist()
    write_json(examples / "digit_0.json", pixels)
    write_json(examples / "api_request.json", {"pixels": pixels})
    write_json(examples / "metadata.json", {"dataset_row": example_id, "actual_digit": 0, "source_partition": "train"})
    write_results(output_dir, summary, comparison, metrics, pairs, errors)
    print(json.dumps(metrics, indent=2), flush=True)
    print(f"Artifacts saved to {output_dir}", flush=True)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts")
    args = parser.parse_args()
    warnings.filterwarnings("error", category=ConvergenceWarning)
    with threadpool_limits(limits=1):
        run(args.output_dir)


if __name__ == "__main__":
    main()
