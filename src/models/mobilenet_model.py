import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights


class PlantDiseaseMobileNetV2(nn.Module):
    def __init__(self, num_classes=10, freeze_features=True):
        super().__init__()

        self.model = mobilenet_v2(
            weights=MobileNet_V2_Weights.DEFAULT
        )

        # Freeze pretrained feature-extraction layers initially.
        if freeze_features:
            for parameter in self.model.features.parameters():
                parameter.requires_grad = False

        # Replace the original 1000-class ImageNet classifier.
        input_features = self.model.classifier[1].in_features

        self.model.classifier[1] = nn.Linear(
            input_features,
            num_classes
        )

    def forward(self, x):
        return self.model(x)


if __name__ == "__main__":
    model = PlantDiseaseMobileNetV2(num_classes=10)

    sample = torch.randn(2, 3, 160, 160)
    output = model(sample)

    total_parameters = sum(
        p.numel() for p in model.parameters()
    )

    trainable_parameters = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print("Model: PlantDiseaseMobileNetV2")
    print("Input shape:", sample.shape)
    print("Output shape:", output.shape)
    print("Total parameters:", f"{total_parameters:,}")
    print("Trainable parameters:", f"{trainable_parameters:,}")
