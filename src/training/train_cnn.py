from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

from src.data_loader import create_data_loaders
from src.models.cnn_model import PlantDiseaseCNN


ROOT = Path.cwd()
CHECKPOINT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"

CHECKPOINT_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

BATCH_SIZE = 16
IMAGE_SIZE = 160
EPOCHS = 10
LEARNING_RATE = 0.001
PATIENCE = 4
SEED = 42
def calculate_class_weights():
    train_data = pd.read_csv(ROOT / "data_splits" / "train.csv")
    counts = train_data["class_index"].value_counts().sort_index()

    weights = len(train_data) / (len(counts) * counts)
    return torch.tensor(weights.values, dtype=torch.float32)


def run_training_epoch(model, loader, criterion, optimizer, device):
    model.train()

    total_loss = 0.0
    all_predictions = []
    all_labels = []

    for images, labels in tqdm(loader, desc="Training", leave=False):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)
        all_predictions.extend(predictions.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    average_loss = total_loss / len(loader.dataset)
    accuracy = accuracy_score(all_labels, all_predictions)
    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    return average_loss, accuracy, macro_f1


def run_validation(model, loader, criterion, device):
    model.eval()

    total_loss = 0.0
    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Validation", leave=False):
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)
            all_predictions.extend(predictions.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    average_loss = total_loss / len(loader.dataset)
    accuracy = accuracy_score(all_labels, all_predictions)
    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    return average_loss, accuracy, macro_f1


def main():
    torch.manual_seed(SEED)

    device = torch.device("cpu")
    print("Training device:", device)

    train_loader, validation_loader, _ = create_data_loaders(
        root_dir=str(ROOT),
        batch_size=BATCH_SIZE,
        image_size=IMAGE_SIZE,
        num_workers=0
    )

    model = PlantDiseaseCNN(num_classes=10).to(device)

    class_weights = calculate_class_weights().to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.0001
    )

    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2
    )

    best_f1 = -1.0
    epochs_without_improvement = 0
    history = []

    print("Training images:", len(train_loader.dataset))
    print("Validation images:", len(validation_loader.dataset))
    print("Model parameters:", sum(p.numel() for p in model.parameters()))
    print("Starting CNN training...")

    for epoch in range(1, EPOCHS + 1):
        print(f"\nEpoch {epoch}/{EPOCHS}")

        train_loss, train_acc, train_f1 = run_training_epoch(
            model, train_loader, criterion, optimizer, device
        )

        val_loss, val_acc, val_f1 = run_validation(
            model, validation_loader, criterion, device
        )

        scheduler.step(val_f1)

        current_lr = optimizer.param_groups[0]["lr"]

        print(f"Training loss:      {train_loss:.4f}")
        print(f"Training accuracy:  {train_acc:.4f}")
        print(f"Training macro-F1:  {train_f1:.4f}")
        print(f"Validation loss:    {val_loss:.4f}")
        print(f"Validation accuracy:{val_acc:.4f}")
        print(f"Validation macro-F1:{val_f1:.4f}")
        print(f"Learning rate:      {current_lr:.6f}")

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "train_macro_f1": train_f1,
            "validation_loss": val_loss,
            "validation_accuracy": val_acc,
            "validation_macro_f1": val_f1,
            "learning_rate": current_lr
        })

        pd.DataFrame(history).to_csv(
            RESULTS_DIR / "cnn_training_history.csv",
            index=False
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            epochs_without_improvement = 0

            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_validation_macro_f1": best_f1,
                "class_weights": class_weights.cpu()
            }, CHECKPOINT_DIR / "cnn_best.pt")

            print("Best model checkpoint saved.")

        else:
            epochs_without_improvement += 1
            print(
                "No validation macro-F1 improvement:",
                epochs_without_improvement,
                "epoch(s)"
            )

        if epochs_without_improvement >= PATIENCE:
            print("\nEarly stopping triggered.")
            break

    print("\nCNN training finished.")
    print(f"Best validation macro-F1: {best_f1:.4f}")
    print("Checkpoint: checkpoints/cnn_best.pt")
    print("History: results/cnn_training_history.csv")


if __name__ == "__main__":
    main()
