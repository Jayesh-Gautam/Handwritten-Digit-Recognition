"""Create README figures from saved experiment results without retraining models."""

import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from digits_model import ROOT, load_model, predict_pixels


def read_text(path):
    return path.read_text(encoding="utf-8")


def save(fig, path):
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    out = ROOT / "artifacts"
    figures = out / "figures"
    figures.mkdir(exist_ok=True)
    split = json.loads(read_text(out / "split_indices.json"))
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    counts = [len(split["train"]), len(split["test"])]
    bars = ax.bar(["Training", "Held-out test"], counts, color=["#2463a6", "#e99b36"], width=0.55)
    ax.bar_label(bars, labels=[f"{count:,} images ({count / sum(counts):.2%})" for count in counts], padding=6)
    ax.set(ylabel="Number of images", ylim=(0, max(counts) * 1.2),
           title="Task 2 | Stratified 80/20 split, random_state=42")
    save(fig, figures / "split_overview.png")

    with (out / "cv_comparison.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    names = [row["model"].replace("logistic_regression", "Logistic Regression").replace("dummy", "Dummy").replace("knn", "KNN") for row in rows]
    positions = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    for offset, metric, label, color in [(-0.2, "accuracy", "Accuracy", "#2463a6"),
                                        (0.2, "f1_macro", "Macro F1", "#32977c")]:
        values = [100 * float(row[f"{metric}_mean"]) for row in rows]
        deviations = [100 * float(row[f"{metric}_std"]) for row in rows]
        bars = ax.bar(positions + offset, values, width=0.4, yerr=deviations, capsize=4, label=label, color=color)
        ax.bar_label(bars, fmt="%.2f%%", padding=9, fontsize=10)
    ax.set(xticks=positions, xticklabels=names, ylabel="Validation score (%)", ylim=(0, 115),
           title="Task 3 | Five-fold training CV: mean and fold standard deviation")
    ax.legend(loc="upper left")
    save(fig, figures / "cv_comparison.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    bars = axes[0].bar(names, [float(row["cv_wall_seconds"]) for row in rows], color="#2463a6", width=0.55)
    axes[0].bar_label(bars, fmt="%.3f", padding=4)
    axes[0].set(ylabel="Seconds", title="Total five-fold CV wall time", ylim=(0, max(float(r["cv_wall_seconds"]) for r in rows) * 1.2))
    for offset, key, label, color in [(-0.2, "fit_time_mean_seconds", "Mean fit", "#32977c"),
                                     (0.2, "score_time_mean_seconds", "Mean scoring", "#e99b36")]:
        bars = axes[1].bar(positions + offset, [1000 * float(row[key]) for row in rows], width=0.4, label=label, color=color)
        axes[1].bar_label(bars, fmt="%.2f", padding=4, fontsize=9)
    axes[1].set(xticks=positions, xticklabels=names, ylabel="Milliseconds", title="Mean time per fold (scoring includes all scorers)")
    axes[1].set_ylim(0, max(1000 * float(r["score_time_mean_seconds"]) for r in rows) * 1.2)
    axes[1].legend()
    fig.suptitle("Task 3 | Runtime comparison from the recorded run")
    save(fig, figures / "cv_runtime.png")

    metrics = json.loads(read_text(out / "metrics.json"))
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    labels = ["Accuracy", "Macro precision", "Macro recall", "Macro F1"]
    values = [100 * metrics[key] for key in ["accuracy", "precision_macro", "recall_macro", "f1_macro"]]
    bars = ax.bar(labels, values, color=["#2463a6", "#32977c", "#e99b36", "#8058a5"], width=0.6)
    ax.bar_label(bars, fmt="%.3f%%", padding=6)
    ax.set(ylabel="Score (%)", ylim=(0, 110), title="Task 4 | Selected KNN on 360 held-out test images")
    save(fig, figures / "test_metrics.png")

    pixels = json.loads(read_text(ROOT / "examples" / "digit_0.json"))
    metadata = json.loads(read_text(ROOT / "examples" / "metadata.json"))
    prediction = predict_pixels(load_model(), pixels)
    (out / "example_prediction.json").write_text(json.dumps(prediction, indent=2) + "\n", encoding="utf-8", newline="\n")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), gridspec_kw={"width_ratios": [1, 1.6]}, layout="constrained")
    axes[0].imshow(pixels, cmap="gray_r", vmin=0, vmax=16)
    axes[0].set_title(f"Input: actual {metadata['actual_digit']} / predicted {prediction['predicted_digit']}\nTraining example, dataset row {metadata['dataset_row']}")
    axes[0].axis("off")
    values = [prediction["probabilities"][str(d)] for d in range(10)]
    axes[1].bar(range(10), values, color=["#32977c" if d == prediction["predicted_digit"] else "#b8c9d9" for d in range(10)])
    axes[1].set(xticks=range(10), xlabel="Digit class", ylabel="Predicted class probability", ylim=(0, 1.12), title="Probabilities from the saved pipeline")
    fig.suptitle("Task 5 | 8 x 8 JSON input and inference output (format demonstration)")
    save(fig, figures / "prediction_example.png")
    print("Generated five README result figures and artifacts/example_prediction.json from saved artifacts.")


if __name__ == "__main__":
    main()
