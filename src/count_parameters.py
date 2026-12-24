from src.models.cnn_model import PlantDiseaseCNN

model = PlantDiseaseCNN()

print(f"{'Layer':35} {'Parameters':>15}")
print("-" * 52)

for name, parameter in model.named_parameters():
    print(f"{name:35} {parameter.numel():>15,}")

print("-" * 52)

total = sum(p.numel() for p in model.parameters())
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f"Total parameters: {total:,}")
print(f"Trainable parameters: {trainable:,}")
