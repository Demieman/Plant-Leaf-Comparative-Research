
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


# --------------------------------------------------
# Paths and configuration
# --------------------------------------------------

RESULTS_DIR = Path("results")
FIGURES_DIR = Path("reports") / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

METRICS_FILE = RESULTS_DIR / "test_metrics.csv"
PER_CLASS_FILE = RESULTS_DIR / "per_class_metrics.csv"
BENCHMARK_FILE = RESULTS_DIR / "inference_benchmark_v2_summary.csv"

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "figure.titlesize": 15
})


# --------------------------------------------------
# Load experimental results
# --------------------------------------------------

metrics = pd.read_csv(METRICS_FILE)
per_class = pd.read_csv(PER_CLASS_FILE)
benchmark = pd.read_csv(BENCHMARK_FILE)

models = ["CNN", "MobileNetV2", "ViT"]

metrics = metrics.set_index("model").loc[models].reset_index()

colors = ["#4472C4", "#ED7D31", "#70AD47"]


def save_figure(filename):
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / filename, bbox_inches="tight")
    plt.close()
    print(f"Saved: {FIGURES_DIR / filename}")


# --------------------------------------------------
# Figure 1: Overall accuracy
# --------------------------------------------------

plt.figure(figsize=(8, 5))

values = metrics["test_accuracy"] * 100

bars = plt.bar(models, values, color=colors)

plt.title("Test Accuracy Comparison")
plt.xlabel("Classification Model")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 105)
plt.grid(axis="y", linestyle="--", alpha=0.4)

for bar, value in zip(bars, values):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 1,
        f"{value:.2f}%",
        ha="center"
    )

save_figure("figure_1_accuracy_comparison.png")


# --------------------------------------------------
# Figure 2: Precision, Recall and F1
# --------------------------------------------------

metric_columns = {
    "Precision": "macro_precision",
    "Recall": "macro_recall",
    "Macro-F1": "macro_f1"
}

x = np.arange(len(models))
width = 0.24

plt.figure(figsize=(10, 6))

for index, (label, column) in enumerate(metric_columns.items()):
    values = metrics[column] * 100

    positions = x + (index - 1) * width

    bars = plt.bar(
        positions,
        values,
        width,
        label=label
    )

    for bar, value in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            f"{value:.1f}",
            ha="center",
            fontsize=8
        )

plt.xticks(x, models)
plt.ylabel("Score (%)")
plt.xlabel("Classification Model")
plt.title("Macro-Averaged Performance Comparison")
plt.ylim(0, 105)
plt.legend()
plt.grid(axis="y", linestyle="--", alpha=0.4)

save_figure("figure_2_macro_metrics_comparison.png")


# --------------------------------------------------
# Figure 3: Per-class F1 comparison
# --------------------------------------------------

class_names = per_class["class_name"].drop_duplicates().tolist()

pivot = per_class.pivot(
    index="class_name",
    columns="model",
    values="f1_score"
)

pivot = pivot[models].reindex(class_names)

ax = pivot.plot(
    kind="bar",
    figsize=(15, 7),
    width=0.8,
    color=colors
)

ax.set_title("Per-Class F1-Score Comparison")
ax.set_xlabel("Tomato Leaf Disease Class")
ax.set_ylabel("F1-Score (%)")
ax.set_ylim(0, 1.08)

ax.set_xticklabels(
    [name.replace("Tomato_", "").replace("Tomato__", "")
     for name in class_names],
    rotation=35,
    ha="right"
)

ax.legend(title="Model")
ax.grid(axis="y", linestyle="--", alpha=0.4)

save_figure("figure_3_per_class_f1_comparison.png")


# --------------------------------------------------
# Figure 4: Model parameter comparison
# --------------------------------------------------

plt.figure(figsize=(8, 5))

parameters = metrics["parameters"] / 1_000_000

bars = plt.bar(models, parameters, color=colors)

plt.title("Model Complexity Comparison")
plt.xlabel("Classification Model")
plt.ylabel("Number of Parameters (Millions)")
plt.grid(axis="y", linestyle="--", alpha=0.4)

for bar, value in zip(bars, parameters):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.03,
        f"{value:.3f}M",
        ha="center"
    )

save_figure("figure_4_model_parameters.png")


# --------------------------------------------------
# Figure 5: Inference performance
# --------------------------------------------------

benchmark = benchmark.set_index("model").loc[models].reset_index()

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Single-image latency
latency = benchmark["latency_mean_ms"]
latency_std = benchmark["latency_std_ms"]

axes[0].bar(
    models,
    latency,
    yerr=latency_std,
    capsize=5,
    color=colors
)

axes[0].set_title("Single-Image Inference Latency")
axes[0].set_ylabel("Milliseconds")
axes[0].set_xlabel("Model")
axes[0].grid(axis="y", linestyle="--", alpha=0.4)

# Batch throughput
throughput = benchmark["throughput_mean_images_sec"]
throughput_std = benchmark["throughput_std_images_sec"]

axes[1].bar(
    models,
    throughput,
    yerr=throughput_std,
    capsize=5,
    color=colors
)

axes[1].set_title("Batch Inference Throughput")
axes[1].set_ylabel("Images per Second")
axes[1].set_xlabel("Model")
axes[1].grid(axis="y", linestyle="--", alpha=0.4)

fig.suptitle("Inference Performance Comparison")

save_figure("figure_5_inference_performance.png")


# --------------------------------------------------
# Completion
# --------------------------------------------------

print("\nAll research figures generated successfully.")
print(f"Output directory: {FIGURES_DIR.resolve()}")

for file in sorted(FIGURES_DIR.glob("*.png")):
    print(file.name)
