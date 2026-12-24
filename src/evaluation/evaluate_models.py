
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from tqdm import tqdm

from src.data_loader import create_data_loaders
from src.models.cnn_model import PlantDiseaseCNN
from src.models.mobilenet_model import PlantDiseaseMobileNetV2
from src.models.vit_model import PlantDiseaseViT


ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results"
CHECKPOINT_DIR = ROOT / "checkpoints"

BATCH_SIZE = 16
IMAGE_SIZE = 160
NUM_CLASSES = 10

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_class_names():
    mapping = pd.read_csv(ROOT / "data_splits" / "class_mapping.csv")
    mapping = mapping.sort_values("class_index")
    return mapping["class_name"].tolist()


def load_models():
    models = {
        "CNN": (
            PlantDiseaseCNN(num_classes=NUM_CLASSES),
            "cnn_best.pt",
        ),
        "MobileNetV2": (
            PlantDiseaseMobileNetV2(
                num_classes=NUM_CLASSES,
                freeze_features=True,
            ),
            "mobilenet_best.pt",
        ),
        "ViT": (
            PlantDiseaseViT(
                num_classes=NUM_CLASSES,
                image_size=160,
                patch_size=16,
                embed_dim=192,
                num_heads=3,
                depth=4,
                mlp_dim=384,
                dropout=0.1,
            ),
            "vit_best.pt",
        ),
    }

    loaded_models = {}

    for name, (model, checkpoint_name) in models.items():
        checkpoint_path = CHECKPOINT_DIR / checkpoint_name

        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}"
            )

        checkpoint = torch.load(
            checkpoint_path,
            map_location=DEVICE
        )

        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(DEVICE)
        model.eval()

        parameter_count = sum(
            parameter.numel()
            for parameter in model.parameters()
        )

        loaded_models[name] = {
            "model": model,
            "epoch": checkpoint.get("epoch", None),
            "best_validation_macro_f1": checkpoint.get(
                "best_validation_macro_f1", None
            ),
            "parameters": parameter_count,
        }

        print(
            f"{name}: checkpoint loaded | "
            f"parameters: {parameter_count:,} | "
            f"best validation macro-F1: "
            f"{loaded_models[name]['best_validation_macro_f1']}"
        )

    return loaded_models


def evaluate_model(name, model, test_loader, class_names):
    all_predictions = []
    all_labels = []

    model.eval()

    with torch.no_grad():
        for images, labels in tqdm(
            test_loader,
            desc=f"Evaluating {name}"
        ):
            images = images.to(DEVICE)

            outputs = model(images)
            predictions = torch.argmax(outputs, dim=1)

            all_predictions.extend(predictions.cpu().tolist())
            all_labels.extend(labels.tolist())

    accuracy = accuracy_score(all_labels, all_predictions)

    report = classification_report(
        all_labels,
        all_predictions,
        labels=list(range(NUM_CLASSES)),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    matrix = confusion_matrix(
        all_labels,
        all_predictions,
        labels=list(range(NUM_CLASSES)),
    )

    metrics = {
        "model": name,
        "test_accuracy": accuracy,
        "macro_precision": report["macro avg"]["precision"],
        "macro_recall": report["macro avg"]["recall"],
        "macro_f1": report["macro avg"]["f1-score"],
        "weighted_precision": report["weighted avg"]["precision"],
        "weighted_recall": report["weighted avg"]["recall"],
        "weighted_f1": report["weighted avg"]["f1-score"],
    }

    per_class = []

    for class_name in class_names:
        values = report[class_name]

        per_class.append({
            "model": name,
            "class_name": class_name,
            "precision": values["precision"],
            "recall": values["recall"],
            "f1_score": values["f1-score"],
            "support": values["support"],
        })

    return metrics, per_class, matrix, all_predictions, all_labels


def save_confusion_matrix(name, matrix, class_names):
    safe_name = name.lower().replace(" ", "_")

    matrix_df = pd.DataFrame(
        matrix,
        index=class_names,
        columns=class_names,
    )

    matrix_df.to_csv(
        RESULTS_DIR / f"{safe_name}_confusion_matrix.csv"
    )

    fig, ax = plt.subplots(figsize=(14, 12))

    image = ax.imshow(matrix, interpolation="nearest")
    fig.colorbar(image, ax=ax)

    ax.set(
        title=f"{name} - Test Confusion Matrix",
        xlabel="Predicted class",
        ylabel="Actual class",
        xticks=range(len(class_names)),
        yticks=range(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
    )

    plt.setp(
        ax.get_xticklabels(),
        rotation=45,
        ha="right",
        rotation_mode="anchor",
        fontsize=8,
    )

    plt.setp(
        ax.get_yticklabels(),
        fontsize=8,
    )

    threshold = matrix.max() / 2 if matrix.max() > 0 else 0

    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            ax.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
                fontsize=7,
            )

    fig.tight_layout()

    fig.savefig(
        RESULTS_DIR / f"{safe_name}_confusion_matrix.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Device:", DEVICE)
    print("Loading class names...")

    class_names = load_class_names()

    print("Number of classes:", len(class_names))
    print("Loading test dataset...")

    _, _, test_loader = create_data_loaders(
        root_dir=str(ROOT),
        batch_size=BATCH_SIZE,
        image_size=IMAGE_SIZE,
        num_workers=0,
    )

    print("Test images:", len(test_loader.dataset))

    models = load_models()

    all_metrics = []
    all_per_class = []
    all_predictions = {}

    reference_labels = None

    for name, model_info in models.items():
        print(f"\n{'=' * 60}")
        print(f"Testing {name}")
        print("=" * 60)

        metrics, per_class, matrix, predictions, labels = evaluate_model(
            name,
            model_info["model"],
            test_loader,
            class_names,
        )

        if reference_labels is None:
            reference_labels = labels
        elif reference_labels != labels:
            raise ValueError(
                "Test labels differ between model evaluations."
            )

        all_predictions[name] = predictions

        metrics["parameters"] = model_info["parameters"]
        metrics["best_checkpoint_epoch"] = model_info["epoch"]
        metrics["best_validation_macro_f1"] = (
            model_info["best_validation_macro_f1"]
        )

        all_metrics.append(metrics)
        all_per_class.extend(per_class)

        save_confusion_matrix(name, matrix, class_names)

        print(f"\n{name} test results:")
        print(f"Accuracy:       {metrics['test_accuracy']:.4f}")
        print(f"Macro precision:{metrics['macro_precision']:.4f}")
        print(f"Macro recall:   {metrics['macro_recall']:.4f}")
        print(f"Macro F1:       {metrics['macro_f1']:.4f}")
        print(f"Weighted F1:    {metrics['weighted_f1']:.4f}")

    # Save individual predictions for paired statistical testing.
    test_csv = pd.read_csv(ROOT / "data_splits" / "test.csv")

    if len(test_csv) != len(reference_labels):
        raise ValueError("Test CSV and prediction counts do not match.")

    if test_csv["class_index"].tolist() != reference_labels:
        raise ValueError(
            "Test CSV order does not match the evaluated labels."
        )

    prediction_df = pd.DataFrame({
        "image_path": test_csv["image_path"],
        "actual_class": test_csv["label"],
        "CNN": [class_names[p] for p in all_predictions["CNN"]],
        "MobileNetV2": [
            class_names[p] for p in all_predictions["MobileNetV2"]
        ],
        "ViT": [class_names[p] for p in all_predictions["ViT"]],
    })

    prediction_df.to_csv(
        RESULTS_DIR / "test_predictions.csv",
        index=False,
    )

    metrics_df = pd.DataFrame(all_metrics)
    per_class_df = pd.DataFrame(all_per_class)

    metrics_df.to_csv(
        RESULTS_DIR / "test_metrics.csv",
        index=False,
    )

    per_class_df.to_csv(
        RESULTS_DIR / "per_class_metrics.csv",
        index=False,
    )

    print("\n" + "=" * 60)
    print("FINAL TEST COMPARISON")
    print("=" * 60)

    print(
        metrics_df[
            [
                "model",
                "test_accuracy",
                "macro_precision",
                "macro_recall",
                "macro_f1",
                "weighted_f1",
            ]
        ].to_string(index=False)
    )

    print("\nPrediction file saved:")
    print(RESULTS_DIR / "test_predictions.csv")

    print("\nEvaluation completed.")
    print("Results saved in:", RESULTS_DIR)


if __name__ == "__main__":
    main()
