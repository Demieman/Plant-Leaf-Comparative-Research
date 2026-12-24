from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class PlantLeafDataset(Dataset):
    def __init__(self, csv_file, root_dir, image_size=160, train=False):
        self.data = pd.read_csv(csv_file)
        self.root_dir = Path(root_dir)

        self.transform = self._build_transform(image_size, train)

    def _build_transform(self, image_size, train):
        operations = [
            transforms.Resize((image_size, image_size))
        ]

        if train:
            operations.extend([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10),
            ])

        operations.extend([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        return transforms.Compose(operations)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data.iloc[index]

        image_path = self.root_dir / row["image_path"]
        image = Image.open(image_path).convert("RGB")
        image = self.transform(image)

        label = int(row["class_index"])

        return image, torch.tensor(label, dtype=torch.long)
