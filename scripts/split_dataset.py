import random
import json
import shutil
from pathlib import Path
from collections import defaultdict

# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "data" / "yolo" / "UA-DETRAC"

SEED = 42
TRAIN_RATIO = 0.80

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


# ==========================================
# DIRECTORY CONFIGURATION
# ==========================================

TRAIN_IMAGES = DATASET / "images" / "train"
TRAIN_LABELS = DATASET / "labels" / "train"

VAL_IMAGES = DATASET / "images" / "val"
VAL_LABELS = DATASET / "labels" / "val"

METADATA = DATASET / "metadata"

TRAIN_METADATA = METADATA / "train.jsonl"
VAL_METADATA = METADATA / "val.jsonl"


# ==========================================
# SAFETY CHECKS
# ==========================================

if not TRAIN_IMAGES.exists():
    raise FileNotFoundError(TRAIN_IMAGES)

if not TRAIN_LABELS.exists():
    raise FileNotFoundError(TRAIN_LABELS)

if VAL_IMAGES.exists() and any(VAL_IMAGES.iterdir()):
    raise RuntimeError(
        "Validation images directory is not empty. "
        "Stopping to prevent accidental overwrites."
    )

if VAL_LABELS.exists() and any(VAL_LABELS.iterdir()):
    raise RuntimeError(
        "Validation labels directory is not empty. "
        "Stopping to prevent accidental overwrites."
    )


# ==========================================
# DISCOVER SEQUENCES
# ==========================================

images = [
    p for p in TRAIN_IMAGES.iterdir()
    if p.suffix.lower() in IMAGE_EXTENSIONS
]

if not images:
    raise RuntimeError("No training images found.")

sequence_images = defaultdict(list)

for image in images:

    # Filename format: MVI_20011_img00001.jpg
    sequence = image.stem.rsplit("_img", 1)[0]

    if sequence == image.stem:
        raise ValueError(
            f"Unexpected image filename: {image.name}"
        )

    sequence_images[sequence].append(image)

sequences = sorted(sequence_images.keys())

if len(sequences) < 2:
    raise RuntimeError(
        "At least two sequences are required for splitting."
    )

print("Total sequences:", len(sequences))
print("Total training images:", len(images))


# ==========================================
# REPRODUCIBLE 80/20 SPLIT
# ==========================================

random.seed(SEED)
random.shuffle(sequences)

split_index = round(len(sequences) * TRAIN_RATIO)

train_sequences = set(sequences[:split_index])
val_sequences = set(sequences[split_index:])

print("\nSequence distribution:")
print("Training sequences:", len(train_sequences))
print("Validation sequences:", len(val_sequences))


# ==========================================
# CREATE VALIDATION DIRECTORIES
# ==========================================

VAL_IMAGES.mkdir(parents=True, exist_ok=True)
VAL_LABELS.mkdir(parents=True, exist_ok=True)


# ==========================================
# MOVE VALIDATION IMAGES AND LABELS
# ==========================================

moved_images = 0
moved_labels = 0

for sequence in val_sequences:

    for image in sequence_images[sequence]:

        label = TRAIN_LABELS / f"{image.stem}.txt"

        if not label.exists():
            raise FileNotFoundError(
                f"Missing label for image: {image.name}"
            )

        shutil.move(
            str(image),
            str(VAL_IMAGES / image.name)
        )

        shutil.move(
            str(label),
            str(VAL_LABELS / label.name)
        )

        moved_images += 1
        moved_labels += 1


# ==========================================
# SPLIT TRACKING METADATA
# ==========================================

if TRAIN_METADATA.exists():

    train_records = []
    val_records = []

    with open(TRAIN_METADATA, "r", encoding="utf-8") as file:

        for line in file:

            if not line.strip():
                continue

            record = json.loads(line)

            if record["sequence"] in val_sequences:
                val_records.append(record)
            else:
                train_records.append(record)

    # Write validation metadata
    with open(VAL_METADATA, "w", encoding="utf-8") as file:

        for record in val_records:
            file.write(json.dumps(record) + "\n")

    # Retain training metadata
    with open(TRAIN_METADATA, "w", encoding="utf-8") as file:

        for record in train_records:
            file.write(json.dumps(record) + "\n")


# ==========================================
# FINAL CHECKS
# ==========================================

remaining_images = list(TRAIN_IMAGES.glob("*"))
validation_images = list(VAL_IMAGES.glob("*"))

remaining_sequences = {
    p.stem.rsplit("_img", 1)[0]
    for p in remaining_images
    if p.suffix.lower() in IMAGE_EXTENSIONS
}

validation_sequences = {
    p.stem.rsplit("_img", 1)[0]
    for p in validation_images
    if p.suffix.lower() in IMAGE_EXTENSIONS
}

assert not remaining_sequences.intersection(validation_sequences)

assert remaining_sequences == train_sequences
assert validation_sequences == val_sequences

print("\n========== SPLIT COMPLETE ==========")

print("Training images:", len(remaining_images))
print("Validation images:", len(validation_images))
print("Moved images:", moved_images)
print("Moved labels:", moved_labels)

print("Training sequences:", len(remaining_sequences))
print("Validation sequences:", len(validation_sequences))

print("\nOfficial test dataset remains untouched.")
print("Dataset location:", DATASET)