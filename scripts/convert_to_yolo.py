import xml.etree.ElementTree as ET
from pathlib import Path
from collections import Counter
from PIL import Image
import shutil
import json
import yaml

# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

DATA_ROOT = ROOT / "data" / "processed" / "UA-DETRAC"
OUTPUT_ROOT = ROOT / "data" / "yolo" / "UA-DETRAC"

SPLITS = ["train", "test"]

# ==========================================
# HELPER FUNCTIONS
# ==========================================

def get_sequence_name(xml_path):
    return xml_path.stem


def get_image_path(images_root, sequence, frame_num):
    filename = f"img{int(frame_num):05d}.jpg"
    return images_root / sequence / filename


def extract_box(box_element):
    return {
        "left": float(box_element.attrib["left"]),
        "top": float(box_element.attrib["top"]),
        "width": float(box_element.attrib["width"]),
        "height": float(box_element.attrib["height"])
    }


def convert_box(box, image_width, image_height):

    left = box["left"]
    top = box["top"]
    width = box["width"]
    height = box["height"]

    if width <= 0 or height <= 0:
        return None

    # Clip boxes to image boundaries
    x1 = max(0.0, min(left, image_width - 1))
    y1 = max(0.0, min(top, image_height - 1))
    x2 = max(0.0, min(left + width, image_width - 1))
    y2 = max(0.0, min(top + height, image_height - 1))

    clipped_width = x2 - x1
    clipped_height = y2 - y1

    if clipped_width <= 0 or clipped_height <= 0:
        return None

    # YOLO normalized center coordinates
    xc = ((x1 + x2) / 2) / image_width
    yc = ((y1 + y2) / 2) / image_height

    w = clipped_width / image_width
    h = clipped_height / image_height

    return xc, yc, w, h


# ==========================================
# DISCOVER CLASSES FROM TRAINING XML
# ==========================================

train_xml_dir = DATA_ROOT / "train" / "annotations"

if not train_xml_dir.exists():
    raise FileNotFoundError(
        f"Training annotations directory not found: {train_xml_dir}"
    )

train_xml_files = sorted(train_xml_dir.glob("*.xml"))

if not train_xml_files:
    raise RuntimeError("No training XML files found.")

classes = set()

for xml_path in train_xml_files:

    root = ET.parse(xml_path).getroot()

    for target in root.findall(".//target"):

        attribute = target.find("attribute")

        if attribute is None:
            raise ValueError(
                f"Missing target attribute in {xml_path}"
            )

        vehicle_type = attribute.attrib.get("vehicle_type")

        if not vehicle_type:
            raise ValueError(
                f"Missing vehicle_type in {xml_path}"
            )

        classes.add(vehicle_type)

classes = sorted(classes)

class_to_id = {
    name: index
    for index, name in enumerate(classes)
}

print("\nDISCOVERED CLASSES:")

for name, index in class_to_id.items():
    print(index, ":", name)


# ==========================================
# CONVERT EACH SPLIT
# ==========================================

overall_stats = Counter()

for split in SPLITS:

    print(f"\n========== PROCESSING {split.upper()} ==========")

    xml_dir = DATA_ROOT / split / "annotations"
    images_root = DATA_ROOT / split / "images"

    output_images = OUTPUT_ROOT / "images" / split
    output_labels = OUTPUT_ROOT / "labels" / split
    metadata_dir = OUTPUT_ROOT / "metadata"

    output_images.mkdir(parents=True, exist_ok=True)
    output_labels.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    xml_files = sorted(xml_dir.glob("*.xml"))

    if not xml_files:
        raise RuntimeError(f"No XML files found in {xml_dir}")

    metadata_path = metadata_dir / f"{split}.jsonl"

    stats = Counter()

    with open(metadata_path, "w", encoding="utf-8") as metadata_file:

        for xml_path in xml_files:

            sequence = get_sequence_name(xml_path)

            root = ET.parse(xml_path).getroot()

            for frame in root.findall(".//frame"):

                frame_num = frame.attrib["num"]

                image_path = get_image_path(
                    images_root,
                    sequence,
                    frame_num
                )

                if not image_path.exists():
                    stats["missing_images"] += 1
                    print("MISSING:", image_path)
                    continue

                # Read actual image dimensions
                with Image.open(image_path) as image:
                    image_width, image_height = image.size

                label_filename = (
                    f"{sequence}_img{int(frame_num):05d}.txt"
                )

                label_path = output_labels / label_filename

                output_image_path = (
                    output_images / label_filename.replace(
                        ".txt", ".jpg"
                    )
                )

                # Preserve original image
                shutil.copy2(image_path, output_image_path)

                yolo_labels = []

                target_list = frame.find("target_list")

                if target_list is not None:

                    for target in target_list.findall("target"):

                        target_id = target.attrib.get("id")

                        box_element = target.find("box")
                        attribute = target.find("attribute")

                        if box_element is None or attribute is None:
                            stats["missing_annotations"] += 1
                            continue

                        vehicle_type = attribute.attrib.get(
                            "vehicle_type"
                        )

                        if vehicle_type not in class_to_id:
                            raise ValueError(
                                f"Unknown class {vehicle_type} "
                                f"in {xml_path}"
                            )

                        box = extract_box(box_element)

                        normalized = convert_box(
                            box,
                            image_width,
                            image_height
                        )

                        if normalized is None:
                            stats["invalid_boxes"] += 1
                            continue

                        class_id = class_to_id[vehicle_type]

                        xc, yc, w, h = normalized

                        yolo_labels.append(
                            f"{class_id} {xc:.6f} {yc:.6f} "
                            f"{w:.6f} {h:.6f}"
                        )

                        stats["objects"] += 1
                        stats[f"class_{vehicle_type}"] += 1

                        # Preserve original tracking information
                        metadata = {
                            "image": output_image_path.name,
                            "sequence": sequence,
                            "frame": int(frame_num),
                            "target_id": target_id,
                            "class": vehicle_type,
                            "original_box": box,
                            "attributes": attribute.attrib,
                            "occlusion": (
                                target.find("occlusion") is not None
                            )
                        }

                        metadata_file.write(
                            json.dumps(metadata) + "\n"
                        )

                # Empty label files are intentional
                label_path.write_text(
                    "\n".join(yolo_labels),
                    encoding="utf-8"
                )

                stats["frames"] += 1

    print(f"\n{split.upper()} RESULTS:")

    for key, value in stats.items():
        print(f"{key}: {value}")

    overall_stats.update(stats)


# ==========================================
# GENERATE YOLO DATASET YAML
# ==========================================

yaml_path = OUTPUT_ROOT / "data.yaml"

dataset_config = {
    "path": str(OUTPUT_ROOT.resolve()).replace("\\", "/"),
    "train": "images/train",
    "test": "images/test",
    "names": {
        index: name
        for name, index in class_to_id.items()
    }
}

with open(yaml_path, "w", encoding="utf-8") as file:
    yaml.safe_dump(
        dataset_config,
        file,
        sort_keys=False
    )

print("\n========== CONVERSION COMPLETE ==========")

print("Output directory:", OUTPUT_ROOT)
print("YOLO configuration:", yaml_path)

print("\nTOTAL STATISTICS:")

for key, value in overall_stats.items():
    print(f"{key}: {value}")