
import time
import gc
import torch
import pandas as pd
from pathlib import Path

from src.data_loader import create_data_loaders
from src.models.cnn_model import PlantDiseaseCNN
from src.models.mobilenet_model import PlantDiseaseMobileNetV2
from src.models.vit_model import PlantDiseaseViT


DEVICE = torch.device("cpu")
BATCH_SIZE = 16
IMAGE_SIZE = 160
WARMUP_BATCHES = 10
NUM_THREADS = 4

ROOT_DIR = Path(__file__).resolve().parents[2]
CHECKPOINT_DIR = ROOT_DIR / "checkpoints"
RESULTS_DIR = ROOT_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)

torch.set_num_threads(NUM_THREADS)


def load_checkpoint(model, checkpoint_path):
    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE
    )

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif isinstance(checkpoint, dict) and "model" in checkpoint:
        state_dict = checkpoint["model"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    return model


def load_model(model_name):
    checkpoint_path = CHECKPOINT_DIR / f"{model_name}_best.pt"

    if model_name == "cnn":
        model = PlantDiseaseCNN(num_classes=10)

    elif model_name == "mobilenet":
        model = PlantDiseaseMobileNetV2(
            num_classes=10,
            freeze_features=True
        )

        # Avoid downloading pretrained ImageNet weights.
        # The trained checkpoint will supply the weights.
        # Set the model's feature layers without downloading weights.
        from torchvision.models import mobilenet_v2
        model.model = mobilenet_v2(weights=None)

        input_features = model.model.classifier[1].in_features
        model.model.classifier[1] = torch.nn.Linear(
            input_features, 10
        )

    elif model_name == "vit":
        model = PlantDiseaseViT(
            num_classes=10,
            image_size=160,
            patch_size=16,
            embed_dim=192,
            num_heads=3,
            depth=4,
            mlp_dim=384,
            dropout=0.1
        )

    else:
        raise ValueError(f"Unknown model: {model_name}")

    return load_checkpoint(model, checkpoint_path)


def benchmark_model(model_name, test_loader):
    print(f"\nBenchmarking {model_name.upper()}...")

    model = load_model(model_name)

    # Warm-up
    with torch.inference_mode():
        for i, (images, _) in enumerate(test_loader):
            if i >= WARMUP_BATCHES:
                break

            model(images.to(DEVICE))

    total_images = 0
    total_time = 0.0

    # Timed inference
    with torch.inference_mode():
        for images, _ in test_loader:
            images = images.to(DEVICE)

            start = time.perf_counter()
            model(images)
            elapsed = time.perf_counter() - start

            total_time += elapsed
            total_images += images.size(0)

    avg_time_ms = total_time / total_images * 1000
    throughput = total_images / total_time

    print("Images:", total_images)
    print(f"Average inference time: {avg_time_ms:.4f} ms/image")
    print(f"Throughput: {throughput:.2f} images/second")

    result = {
        "model": model_name.upper(),
        "test_images": total_images,
        "total_inference_time_seconds": total_time,
        "average_inference_time_ms": avg_time_ms,
        "throughput_images_per_second": throughput
    }

    del model
    gc.collect()

    return result


def main():
    print("Device:", DEVICE)
    print("CPU threads:", torch.get_num_threads())
    print("Image size:", IMAGE_SIZE)
    print("Batch size:", BATCH_SIZE)

    _, _, test_loader = create_data_loaders(
        root_dir=str(ROOT_DIR),
        batch_size=BATCH_SIZE,
        image_size=IMAGE_SIZE
    )

    results = []

    for model_name in ["cnn", "mobilenet", "vit"]:
        results.append(
            benchmark_model(model_name, test_loader)
        )

    df = pd.DataFrame(results)

    output_path = RESULTS_DIR / "inference_benchmark.csv"
    df.to_csv(output_path, index=False)

    print("\nINFERENCE BENCHMARK RESULTS")
    print(df.to_string(index=False))
    print("\nSaved:", output_path)


if __name__ == "__main__":
    main()
