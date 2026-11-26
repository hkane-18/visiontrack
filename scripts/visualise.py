
from pathlib import Path
from PIL import Image, ImageDraw
import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/yolo/UA-DETRAC"

# Load class names
with open(DATA / "data.yaml", "r") as f:
    config = yaml.safe_load(f)

names = config["names"]

# Select training images
image_dir = DATA / "images/train"
label_dir = DATA / "labels/train"

# Find images having annotations
images = sorted(image_dir.glob("*.jpg"))

selected = None

for image_path in images:
    label_path = label_dir / (image_path.stem + ".txt")

    if label_path.exists() and label_path.stat().st_size > 0:
        selected = image_path
        break

if selected is None:
    raise RuntimeError("No annotated images found!")

label_path = label_dir / (selected.stem + ".txt")

image = Image.open(selected).convert("RGB")
draw = ImageDraw.Draw(image)

width, height = image.size

with open(label_path, "r") as f:
    for line in f:

        values = line.strip().split()

        if len(values) != 5:
            continue

        class_id, xc, yc, w, h = map(float, values)

        # Convert normalized coordinates to pixels
        x1 = (xc - w / 2) * width
        y1 = (yc - h / 2) * height
        x2 = (xc + w / 2) * width
        y2 = (yc + h / 2) * height

        class_name = names[int(class_id)]

        draw.rectangle(
            [x1, y1, x2, y2],
            outline="red",
            width=3
        )

        draw.text(
            (x1, max(0, y1 - 15)),
            class_name,
            fill="yellow"
        )

# Save visualisation
output = ROOT / "sample_visualization.jpg"
image.save(output)

print("Image:", selected)
print("Saved visualization:", output)
