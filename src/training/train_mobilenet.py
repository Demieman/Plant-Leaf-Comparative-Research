from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

from src.data_loader import create_data_loaders
from src.models.mobilenet_model import PlantDiseaseMobileNetV2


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


def run_epoch(model, loader, criterion, optimizer, device, training):
    model.train() if training else model.eval()

    total_loss = 0.0
    all_predictions = []
    all_labels = []

    context = torch.enable_grad() if training else torch.no_grad()

    with context:
        for images, labels in tqdm(loader, leave=False):
            images = images.to(device)
            labels = labels.to(device)

            if training:
                optimizer.zero_grad(set_to_none=True)

            outputs = model(images)
            loss = criterion(outputs, labels)

            if training:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)

            all_predictions.extend(
                outputs.argmax(dim=1).cpu().tolist()
            )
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

    model = PlantDiseaseMobileNetV2(
        num_classes=10,
        freeze_features=True
    ).to(device)

    class_weights = calculate_class_weights().to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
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
    no_improvement = 0
    history = []

    print("Training images:", len(train_loader.dataset))
    print("Validation images:", len(validation_loader.dataset))
    print("Total parameters:", sum(p.numel() for p in model.parameters()))
    print("Trainable parameters:", sum(
        p.numel() for p in model.parameters() if p.requires_grad
    ))

    for epoch in range(1, EPOCHS + 1):
        print(f"\nEpoch {epoch}/{EPOCHS}")

        train_loss, train_acc, train_f1 = run_epoch(
            model, train_loader, criterion, optimizer, device, True
        )

        val_loss, val_acc, val_f1 = run_epoch(
            model, validation_loader, criterion, optimizer, device, False
        )

        scheduler.step(val_f1)
        current_lr = optimizer.param_groups[0]["lr"]

        print(f"Training loss:       {train_loss:.4f}")
        print(f"Training accuracy:   {train_acc:.4f}")
        print(f"Training macro-F1:   {train_f1:.4f}")
        print(f"Validation loss:     {val_loss:.4f}")
        print(f"Validation accuracy: {val_acc:.4f}")
        print(f"Validation macro-F1: {val_f1:.4f}")
        print(f"Learning rate:       {current_lr:.6f}")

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
            RESULTS_DIR / "mobilenet_training_history.csv",
            index=False
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            no_improvement = 0

            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "best_validation_macro_f1": best_f1
            }, CHECKPOINT_DIR / "mobilenet_best.pt")

            print("Best MobileNetV2 checkpoint saved.")

        else:
            no_improvement += 1
            print("No improvement:", no_improvement)

        if no_improvement >= PATIENCE:
            print("\nEarly stopping triggered.")
            break

    print("\nMobileNetV2 training finished.")
    print(f"Best validation macro-F1: {best_f1:.4f}")


if __name__ == "__main__":
    main()
