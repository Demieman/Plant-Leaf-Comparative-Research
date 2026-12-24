from pathlib import Path

import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "classification_dataset_10"
OUTPUT_DIR = ROOT / "data_splits"

SEED = 42
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

records = []
invalid_files = []

print("Scanning dataset...")

for class_dir in sorted(DATASET_DIR.iterdir()):
    if not class_dir.is_dir():
        continue

    label = class_dir.name

    for image_path in sorted(class_dir.iterdir()):
        if not image_path.is_file():
            continue

        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        try:
            with Image.open(image_path) as image:
                image.verify()

            records.append({
                "image_path": image_path.relative_to(ROOT).as_posix(),
                "label": label
            })

        except Exception as error:
            invalid_files.append((str(image_path), str(error)))

df = pd.DataFrame(records)

if df.empty:
    raise RuntimeError("No valid images were found.")

class_names = sorted(df["label"].unique())
class_to_index = {name: index for index, name in enumerate(class_names)}

df["class_index"] = df["label"].map(class_to_index)

print(f"\nValid images: {len(df)}")
print(f"Classes: {len(class_names)}")
print(f"Invalid images: {len(invalid_files)}")

train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    stratify=df["label"],
    random_state=SEED
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    stratify=temp_df["label"],
    random_state=SEED
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

train_df.to_csv(OUTPUT_DIR / "train.csv", index=False)
val_df.to_csv(OUTPUT_DIR / "validation.csv", index=False)
test_df.to_csv(OUTPUT_DIR / "test.csv", index=False)

pd.DataFrame({
    "class_index": range(len(class_names)),
    "class_name": class_names
}).to_csv(OUTPUT_DIR / "class_mapping.csv", index=False)

print("\nDATASET SPLIT")
print(f"Training:   {len(train_df)} ({len(train_df)/len(df)*100:.2f}%)")
print(f"Validation: {len(val_df)} ({len(val_df)/len(df)*100:.2f}%)")
print(f"Testing:    {len(test_df)} ({len(test_df)/len(df)*100:.2f}%)")

print("\nCLASS DISTRIBUTION")
for name in class_names:
    print(
        f"{name}: "
        f"Train={sum(train_df.label == name)}, "
        f"Validation={sum(val_df.label == name)}, "
        f"Test={sum(test_df.label == name)}"
    )

print("\nSaved files:")
print("data_splits/train.csv")
print("data_splits/validation.csv")
print("data_splits/test.csv")
print("data_splits/class_mapping.csv")

if invalid_files:
    print("\nInvalid files:")
    for path, error in invalid_files:
        print(path, error)
