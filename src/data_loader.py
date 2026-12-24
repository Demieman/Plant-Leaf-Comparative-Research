import torch
from torch.utils.data import DataLoader

from src.dataset import PlantLeafDataset


def create_data_loaders(
    root_dir=".",
    batch_size=16,
    image_size=160,
    num_workers=0
):
    train_dataset = PlantLeafDataset(
        "data_splits/train.csv",
        root_dir,
        image_size,
        train=True
    )

    validation_dataset = PlantLeafDataset(
        "data_splits/validation.csv",
        root_dir,
        image_size,
        train=False
    )

    test_dataset = PlantLeafDataset(
        "data_splits/test.csv",
        root_dir,
        image_size,
        train=False
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    return train_loader, validation_loader, test_loader


if __name__ == "__main__":
    train_loader, validation_loader, test_loader = create_data_loaders()

    images, labels = next(iter(train_loader))

    print("Training batches:", len(train_loader))
    print("Validation batches:", len(validation_loader))
    print("Testing batches:", len(test_loader))
    print("Batch image shape:", images.shape)
    print("Batch label shape:", labels.shape)
    print("Device available:", "CUDA" if torch.cuda.is_available() else "CPU")
