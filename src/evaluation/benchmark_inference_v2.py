
import gc
import json
import random
import time
import platform
from pathlib import Path

import pandas as pd
import torch

from src.data_loader import create_data_loaders
from src.models.cnn_model import PlantDiseaseCNN
from src.models.mobilenet_model import PlantDiseaseMobileNetV2
from src.models.vit_model import PlantDiseaseViT


# --------------------------------------------------
# Configuration
# --------------------------------------------------

DEVICE = torch.device("cpu")
IMAGE_SIZE = 160
NUM_THREADS = 4
REPETITIONS = 5
WARMUP_BATCHES = 10
BATCH_SIZE = 16
SEED = 42

torch.set_num_threads(NUM_THREADS)
random.seed(SEED)

ROOT = Path(".")
CHECKPOINT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)


# --------------------------------------------------
# Load checkpoints and models
# --------------------------------------------------

def load_checkpoint(path):
    checkpoint = torch.load(
        path,
        map_location=DEVICE,
        weights_only=False
    )

    if "model_state_dict" in checkpoint:
        return checkpoint["model_state_dict"]

    if "model" in checkpoint:
        model_data = checkpoint["model"]

        if isinstance(model_data, dict):
            return model_data

    return checkpoint


def load_model(model_name):
    if model_name == "CNN":
        model = PlantDiseaseCNN(num_classes=10)
        checkpoint_path = CHECKPOINT_DIR / "cnn_best.pt"

    elif model_name == "MobileNetV2":
        model = PlantDiseaseMobileNetV2(
            num_classes=10,
            freeze_features=True
        )
        checkpoint_path = CHECKPOINT_DIR / "mobilenet_best.pt"

    elif model_name == "ViT":
        model = PlantDiseaseViT(
            image_size=160,
            patch_size=16,
            num_classes=10,
            embed_dim=192,
            num_heads=3,
            depth=4,
            mlp_dim=384,
            dropout=0.1
        )
        checkpoint_path = CHECKPOINT_DIR / "vit_best.pt"

    else:
        raise ValueError(f"Unknown model: {model_name}")

    state_dict = load_checkpoint(checkpoint_path)
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    return model


# --------------------------------------------------
# Warm-up
# --------------------------------------------------

def warm_up(model, images):
    with torch.inference_mode():
        for _ in range(WARMUP_BATCHES):
            model(images)

    return


# --------------------------------------------------
# Single-image latency
# --------------------------------------------------

def measure_single_image(model, test_loader):
    images, _ = next(iter(test_loader))
    image = images[0:1].to(DEVICE)

    warm_up(model, image)

    measurements = []

    with torch.inference_mode():
        for _ in range(REPETITIONS):
            start = time.perf_counter()
            model(image)
            elapsed = time.perf_counter() - start

            measurements.append(elapsed * 1000)

    return measurements


# --------------------------------------------------
# Batch inference throughput
# --------------------------------------------------

def measure_batch_throughput(model, test_loader):
    measurements = []

    batches = list(test_loader)

    for _ in range(REPETITIONS):
        total_images = 0
        start = time.perf_counter()

        with torch.inference_mode():
            for images, _ in batches:
                images = images.to(DEVICE)
                model(images)
                total_images += images.size(0)

        elapsed = time.perf_counter() - start

        measurements.append(
            total_images / elapsed
        )

    return measurements


# --------------------------------------------------
# Statistics
# --------------------------------------------------

def summarize(values):
    return {
        "mean": sum(values) / len(values),
        "std": pd.Series(values).std(),
        "min": min(values),
        "max": max(values)
    }


# --------------------------------------------------
# Main benchmark
# --------------------------------------------------

def main():
    print("Loading test dataset...")

    _, _, test_loader = create_data_loaders(
        root_dir=".",
        batch_size=BATCH_SIZE,
        image_size=IMAGE_SIZE,
        num_workers=0
    )

    model_names = ["CNN", "MobileNetV2", "ViT"]

    results = []

    print("\nStarting improved CPU benchmark...")
    print(f"Device: {DEVICE}")
    print(f"CPU threads: {NUM_THREADS}")
    print(f"Repetitions: {REPETITIONS}")

    for repetition in range(REPETITIONS):
        order = model_names.copy()
        random.shuffle(order)

        print(f"\nRepetition {repetition + 1}/{REPETITIONS}")
        print("Order:", " -> ".join(order))

        for model_name in order:
            print(f"\nBenchmarking {model_name}...")

            model = load_model(model_name)

            # Single-image latency
            single_times = measure_single_image(
                model,
                test_loader
            )

            # Batch throughput
            throughput_values = measure_batch_throughput(
                model,
                test_loader
            )

            results.append({
                "model": model_name,
                "repetition": repetition + 1,
                "single_image_latency_ms": sum(single_times) / len(single_times),
                "batch_throughput_images_sec": sum(throughput_values) / len(throughput_values)
            })

            del model
            gc.collect()

    # Save individual repetition results
    raw_df = pd.DataFrame(results)

    raw_path = RESULTS_DIR / "inference_benchmark_v2_raw.csv"
    raw_df.to_csv(raw_path, index=False)

    # Aggregate statistics
    summary_rows = []

    for model_name in model_names:
        model_data = raw_df[raw_df["model"] == model_name]

        latency = summarize(
            model_data["single_image_latency_ms"].tolist()
        )

        throughput = summarize(
            model_data["batch_throughput_images_sec"].tolist()
        )

        summary_rows.append({
            "model": model_name,
            "latency_mean_ms": latency["mean"],
            "latency_std_ms": latency["std"],
            "latency_min_ms": latency["min"],
            "latency_max_ms": latency["max"],
            "throughput_mean_images_sec": throughput["mean"],
            "throughput_std_images_sec": throughput["std"],
            "throughput_min_images_sec": throughput["min"],
            "throughput_max_images_sec": throughput["max"]
        })

    summary_df = pd.DataFrame(summary_rows)

    summary_path = RESULTS_DIR / "inference_benchmark_v2_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    # Hardware and configuration information
    hardware = {
        "processor": platform.processor(),
        "machine": platform.machine(),
        "physical_cores": 4,
        "logical_processors": 8,
        "total_ram_gb": 15.73,
        "device": str(DEVICE),
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "image_size": IMAGE_SIZE,
        "batch_size": BATCH_SIZE,
        "cpu_threads": NUM_THREADS,
        "repetitions": REPETITIONS,
        "warmup_batches": WARMUP_BATCHES,
        "timing_scope": "Model forward pass only; excludes image loading and preprocessing."
    }

    hardware_path = RESULTS_DIR / "inference_benchmark_v2_hardware.json"

    with open(hardware_path, "w", encoding="utf-8") as file:
        json.dump(hardware, file, indent=4)

    print("\n" + "=" * 65)
    print("IMPROVED INFERENCE BENCHMARK RESULTS")
    print("=" * 65)

    print(summary_df.to_string(index=False))

    print("\nSaved files:")
    print(raw_path)
    print(summary_path)
    print(hardware_path)

    print("\nBenchmark completed successfully.")


if __name__ == "__main__":
    main()
