from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torchvision import transforms

from src.models.cnn_model import PlantDiseaseCNN
from src.models.mobilenet_model import PlantDiseaseMobileNetV2
from src.models.vit_model import PlantDiseaseViT


# --------------------------------------------------
# Project configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
CLASS_MAPPING_FILE = PROJECT_ROOT / "data_splits" / "class_mapping.csv"

IMAGE_SIZE = 160
DEVICE = torch.device("cpu")

torch.set_num_threads(4)


# --------------------------------------------------
# Load class names
# --------------------------------------------------

class_mapping = pd.read_csv(CLASS_MAPPING_FILE)
class_mapping = class_mapping.sort_values("class_index")

CLASS_NAMES = class_mapping["class_name"].tolist()

if len(CLASS_NAMES) != 10:
    raise ValueError(
        f"Expected 10 classes, but found {len(CLASS_NAMES)}."
    )


# --------------------------------------------------
# Image preprocessing
# Same preprocessing used during evaluation
# --------------------------------------------------

preprocess = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# --------------------------------------------------
# Load trained model checkpoints
# --------------------------------------------------

def load_checkpoint(model, checkpoint_name):
    checkpoint_path = CHECKPOINT_DIR / checkpoint_name

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    return model


def load_all_models():

    print("Loading trained models...")

    models = {
        "CNN": load_checkpoint(
            PlantDiseaseCNN(num_classes=10),
            "cnn_best.pt"
        ),

        "MobileNetV2": load_checkpoint(
            PlantDiseaseMobileNetV2(
                num_classes=10,
                freeze_features=True
            ),
            "mobilenet_best.pt"
        ),

        "ViT": load_checkpoint(
            PlantDiseaseViT(
                num_classes=10,
                image_size=160,
                patch_size=16,
                embed_dim=192,
                num_heads=3,
                depth=4,
                mlp_dim=384,
                dropout=0.1
            ),
            "vit_best.pt"
        )
    }

    print("All three trained models loaded successfully.")

    return models


# Load models once when this module is imported.
MODELS = load_all_models()


# --------------------------------------------------
# Prediction function
# --------------------------------------------------

def predict_image(image):

    if not isinstance(image, Image.Image):
        raise TypeError("Input must be a PIL Image.")

    image = image.convert("RGB")

    input_tensor = preprocess(image).unsqueeze(0).to(DEVICE)

    results = {}

    with torch.inference_mode():

        for model_name, model in MODELS.items():

            outputs = model(input_tensor)

            probabilities = torch.softmax(outputs, dim=1)[0]

            top_probabilities, top_indices = torch.topk(
                probabilities,
                k=3
            )

            top_predictions = []

            for probability, class_index in zip(
                top_probabilities.tolist(),
                top_indices.tolist()
            ):
                top_predictions.append({
                    "class_index": class_index,
                    "class_name": CLASS_NAMES[class_index],
                    "confidence": round(probability * 100, 2)
                })

            results[model_name] = {
                "predicted_class": top_predictions[0]["class_name"],
                "predicted_class_index": top_predictions[0]["class_index"],
                "confidence": top_predictions[0]["confidence"],
                "top_predictions": top_predictions
            }

    return results
