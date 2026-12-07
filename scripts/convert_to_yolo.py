"""Convert only the sequences listed in recommended_splits.csv to YOLO format."""

from __future__ import annotations

import argparse
import csv
import math
import re
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import yaml
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_ROOT = ROOT / "data" / "processed" / "UA-DETRAC"
DEFAULT_MANIFEST = (
    DEFAULT_SOURCE_ROOT / "selection_report" / "recommended_splits.csv"
)
DEFAULT_OUTPUT_ROOT = ROOT / "data" / "yolo" / "UA-DETRAC"

CLASS_NAMES = ("bus", "car", "others", "van")
CLASS_TO_ID = {name: index for index, name in enumerate(CLASS_NAMES)}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
OUTPUT_SPLITS = {"train": "train", "validation": "val", "test": "test"}
FRAME_STEM = re.compile(r"img(\d+)", re.IGNORECASE)


@dataclass(frozen=True)
class SequenceSelection:
    split: str
    source_split: str
    sequence: str


def load_manifest(manifest_path: Path) -> list[SequenceSelection]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    required_columns = {"split", "sequence", "source_split"}
    selections: list[SequenceSelection] = []
    seen_sequences: set[str] = set()

    with manifest_path.open(
        "r", newline="", encoding="utf-8-sig"
    ) as csv_file:
        reader = csv.DictReader(csv_file)
        if not required_columns.issubset(reader.fieldnames or []):
            raise ValueError(
                "Manifest must contain columns: "
                + ", ".join(sorted(required_columns))
            )

        for line_number, row in enumerate(reader, start=2):
            split = (row.get("split") or "").strip().lower()
            source_split = (row.get("source_split") or "").strip().lower()
            sequence = (row.get("sequence") or "").strip()

            if split not in OUTPUT_SPLITS:
                raise ValueError(
                    f"Invalid split on manifest line {line_number}: {split!r}"
                )
            if source_split not in {"train", "test"}:
                raise ValueError(
                    "Invalid source_split on manifest line "
                    f"{line_number}: {source_split!r}"
                )
            if (
                not sequence
                or Path(sequence).name != sequence
                or sequence in {".", ".."}
            ):
                raise ValueError(
                    f"Invalid sequence name on manifest line {line_number}: "
                    f"{sequence!r}"
                )
            if sequence in seen_sequences:
                raise ValueError(
                    f"Sequence appears more than once in manifest: {sequence}"
                )

            seen_sequences.add(sequence)
            selections.append(
                SequenceSelection(split, source_split, sequence)
            )

    if not selections:
        raise ValueError(f"No sequence rows found in {manifest_path}")

    missing_splits = set(OUTPUT_SPLITS) - {
        selection.split for selection in selections
    }
    if missing_splits:
        raise ValueError(
            "Manifest must include train, validation, and test rows; "
            f"missing: {', '.join(sorted(missing_splits))}"
        )

    return selections


def sequence_paths(
    source_root: Path, selection: SequenceSelection
) -> tuple[Path, Path]:
    split_root = source_root / selection.source_split
    return (
        split_root / "annotations" / f"{selection.sequence}.xml",
        split_root / "images" / selection.sequence,
    )


def index_images(images_dir: Path) -> dict[int, Path]:
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Image sequence not found: {images_dir}")

    images: dict[int, Path] = {}
    for path in images_dir.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        match = FRAME_STEM.fullmatch(path.stem)
        if match is None:
            continue
        frame_number = int(match.group(1))
        if frame_number in images:
            raise ValueError(
                f"Multiple images found for frame {frame_number} in "
                f"{images_dir}"
            )
        images[frame_number] = path
    return images


def read_box(target: ET.Element, xml_path: Path) -> tuple[float, ...]:
    box = target.find("box")
    if box is None:
        raise ValueError(f"Target is missing a box in {xml_path}")
    try:
        coordinates = tuple(
            float(box.attrib[key])
            for key in ("left", "top", "width", "height")
        )
    except (KeyError, ValueError) as error:
        raise ValueError(f"Invalid box in {xml_path}: {box.attrib}") from error
    if not all(math.isfinite(value) for value in coordinates):
        raise ValueError(f"Non-finite box coordinates in {xml_path}")
    return coordinates


def validate_source_sequence(
    source_root: Path, selection: SequenceSelection
) -> None:
    xml_path, images_dir = sequence_paths(source_root, selection)
    if not xml_path.is_file():
        raise FileNotFoundError(f"Annotation not found: {xml_path}")

    image_by_frame = index_images(images_dir)
    root = ET.parse(xml_path).getroot()
    frames = root.findall(".//frame")
    if not frames:
        raise ValueError(f"No frames found in annotation: {xml_path}")

    frame_numbers: set[int] = set()
    for frame in frames:
        try:
            frame_number = int(frame.attrib["num"])
        except (KeyError, ValueError) as error:
            raise ValueError(f"Invalid frame number in {xml_path}") from error
        if frame_number < 0 or frame_number in frame_numbers:
            raise ValueError(
                f"Invalid or duplicate frame number {frame_number} in "
                f"{xml_path}"
            )
        frame_numbers.add(frame_number)

        image_path = image_by_frame.get(frame_number)
        if image_path is None:
            raise FileNotFoundError(
                f"No image for frame {frame_number} in {images_dir}"
            )
        with Image.open(image_path) as image:
            if image.width <= 0 or image.height <= 0:
                raise ValueError(f"Invalid image dimensions: {image_path}")

        target_list = frame.find("target_list")
        if target_list is None:
            continue
        for target in target_list.findall("target"):
            attribute = target.find("attribute")
            vehicle_type = (
                attribute.attrib.get("vehicle_type")
                if attribute is not None
                else None
            )
            if vehicle_type not in CLASS_TO_ID:
                raise ValueError(
                    f"Unknown or missing vehicle_type in {xml_path}: "
                    f"{vehicle_type!r}"
                )
            read_box(target, xml_path)


def normalize_box(
    box: tuple[float, ...], image_width: int, image_height: int
) -> tuple[float, float, float, float] | None:
    left, top, width, height = box
    if width <= 0 or height <= 0:
        return None

    x1 = max(0.0, min(left, float(image_width)))
    y1 = max(0.0, min(top, float(image_height)))
    x2 = max(0.0, min(left + width, float(image_width)))
    y2 = max(0.0, min(top + height, float(image_height)))
    clipped_width = x2 - x1
    clipped_height = y2 - y1
    if clipped_width <= 0 or clipped_height <= 0:
        return None

    return (
        ((x1 + x2) / 2) / image_width,
        ((y1 + y2) / 2) / image_height,
        clipped_width / image_width,
        clipped_height / image_height,
    )


def convert_sequence(
    source_root: Path,
    output_root: Path,
    selection: SequenceSelection,
    statistics: Counter[str],
) -> None:
    xml_path, images_dir = sequence_paths(source_root, selection)
    image_by_frame = index_images(images_dir)
    root = ET.parse(xml_path).getroot()
    output_split = OUTPUT_SPLITS[selection.split]
    output_images = output_root / "images" / output_split
    output_labels = output_root / "labels" / output_split

    for frame in root.findall(".//frame"):
        frame_number = int(frame.attrib["num"])
        image_path = image_by_frame[frame_number]
        with Image.open(image_path) as image:
            image_width, image_height = image.size

        image_name = (
            f"{selection.sequence}_img{frame_number:05d}"
            f"{image_path.suffix.lower()}"
        )
        output_image = output_images / image_name
        output_label = output_labels / f"{Path(image_name).stem}.txt"
        shutil.copy2(image_path, output_image)

        labels: list[str] = []
        target_list = frame.find("target_list")
        if target_list is not None:
            for target in target_list.findall("target"):
                attribute = target.find("attribute")
                vehicle_type = attribute.attrib["vehicle_type"]
                normalized = normalize_box(
                    read_box(target, xml_path), image_width, image_height
                )
                if normalized is None:
                    statistics["invalid_boxes"] += 1
                    continue
                x_center, y_center, width, height = normalized
                labels.append(
                    f"{CLASS_TO_ID[vehicle_type]} "
                    f"{x_center:.6f} {y_center:.6f} "
                    f"{width:.6f} {height:.6f}"
                )
                statistics[f"class_{vehicle_type}"] += 1
                statistics["objects"] += 1

        output_label.write_text("\n".join(labels), encoding="utf-8")
        statistics["frames"] += 1


def write_data_yaml(output_root: Path) -> None:
    config = {
        "path": output_root.resolve().as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {index: name for index, name in enumerate(CLASS_NAMES)},
    }
    with (output_root / "data.yaml").open(
        "w", encoding="utf-8", newline="\n"
    ) as yaml_file:
        yaml.safe_dump(config, yaml_file, sort_keys=False)


def validate_label_file(label_path: Path) -> None:
    for line_number, line in enumerate(
        label_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        values = line.split()
        if len(values) != 5:
            raise ValueError(
                f"Invalid YOLO label in {label_path}, line {line_number}"
            )
        try:
            class_id = int(values[0])
            coordinates = [float(value) for value in values[1:]]
        except ValueError as error:
            raise ValueError(
                f"Non-numeric YOLO label in {label_path}, "
                f"line {line_number}"
            ) from error
        if class_id not in range(len(CLASS_NAMES)):
            raise ValueError(f"Invalid class ID in {label_path}")
        if not all(
            math.isfinite(value) and 0 <= value <= 1
            for value in coordinates
        ):
            raise ValueError(
                f"Coordinates outside [0, 1] in {label_path}, "
                f"line {line_number}"
            )
        if coordinates[2] <= 0 or coordinates[3] <= 0:
            raise ValueError(f"Non-positive box size in {label_path}")


def validate_dataset(
    output_root: Path, selections: list[SequenceSelection]
) -> dict[str, int]:
    expected_sequences = {
        output_split: {
            selection.sequence
            for selection in selections
            if OUTPUT_SPLITS[selection.split] == output_split
        }
        for output_split in OUTPUT_SPLITS.values()
    }
    counts: dict[str, int] = {}

    if not (output_root / "data.yaml").is_file():
        raise FileNotFoundError(f"Missing YOLO configuration: {output_root}")
    config = yaml.safe_load((output_root / "data.yaml").read_text(
        encoding="utf-8"
    ))
    if not isinstance(config, dict):
        raise ValueError(f"Invalid YOLO configuration: {output_root / 'data.yaml'}")
    for key, expected in (
        ("path", output_root.resolve().as_posix()),
        ("train", "images/train"),
        ("val", "images/val"),
        ("test", "images/test"),
    ):
        if config.get(key) != expected:
            raise ValueError(
                f"Unexpected {key!r} in {output_root / 'data.yaml'}"
            )
    if config.get("names") != {
        index: name for index, name in enumerate(CLASS_NAMES)
    }:
        raise ValueError(f"Unexpected class mapping in {output_root / 'data.yaml'}")

    for split, sequences in expected_sequences.items():
        images_root = output_root / "images" / split
        labels_root = output_root / "labels" / split
        if not images_root.is_dir() or not labels_root.is_dir():
            raise FileNotFoundError(f"Missing {split} images or labels folder")

        images = [
            path
            for path in images_root.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ]
        labels = list(labels_root.rglob("*.txt"))
        image_stems = {path.relative_to(images_root).with_suffix("") for path in images}
        label_stems = {path.relative_to(labels_root).with_suffix("") for path in labels}
        if image_stems != label_stems:
            raise ValueError(f"{split} image and label files do not match")

        actual_sequences: set[str] = set()
        for image in images:
            match = re.fullmatch(r"(.+)_img\d+", image.stem, re.IGNORECASE)
            if match is None:
                raise ValueError(f"Unexpected image filename: {image}")
            actual_sequences.add(match.group(1))

        if actual_sequences != sequences:
            raise ValueError(
                f"{split} sequences differ from manifest; "
                f"missing={sorted(sequences - actual_sequences)}, "
                f"unexpected={sorted(actual_sequences - sequences)}"
            )
        for label in labels:
            validate_label_file(label)
        counts[split] = len(images)

    return counts


def ensure_safe_output(
    source_root: Path, manifest_path: Path, output_root: Path
) -> None:
    source_root = source_root.resolve()
    manifest_path = manifest_path.resolve()
    output_root = output_root.resolve()
    if (
        output_root == source_root
        or source_root in output_root.parents
        or output_root in source_root.parents
    ):
        raise ValueError(
            "Output must not be the source root or a parent/child of it."
        )
    if output_root == manifest_path or manifest_path in output_root.parents:
        raise ValueError("Output must not contain or replace the manifest.")


def convert_dataset(
    source_root: Path,
    manifest_path: Path,
    output_root: Path,
    overwrite: bool = False,
) -> dict[str, int]:
    selections = load_manifest(manifest_path)
    ensure_safe_output(source_root, manifest_path, output_root)

    if output_root.is_symlink():
        raise ValueError(f"Refusing to replace symlink: {output_root}")
    if output_root.exists():
        if not output_root.is_dir():
            raise FileExistsError(f"Output path is not a directory: {output_root}")
        if not overwrite:
            raise FileExistsError(
                f"Output already exists: {output_root}. "
                "Use --overwrite to replace this generated dataset."
            )

    print("Pre-validating selected source sequences...")
    for selection in selections:
        validate_source_sequence(source_root, selection)
    print(f"Validated {len(selections)} selected sequences.")

    if output_root.exists():
        shutil.rmtree(output_root)
    for split in OUTPUT_SPLITS.values():
        (output_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    statistics: Counter[str] = Counter()
    for selection in selections:
        print(
            f"{selection.sequence}: {selection.source_split} "
            f"-> {OUTPUT_SPLITS[selection.split]}"
        )
        convert_sequence(source_root, output_root, selection, statistics)

    write_data_yaml(output_root)
    image_counts = validate_dataset(output_root, selections)
    for split, count in image_counts.items():
        print(f"{split}: {count} images")
    print(f"Objects written: {statistics['objects']}")
    print(f"Invalid boxes skipped: {statistics['invalid_boxes']}")
    print(f"YOLO dataset ready: {output_root.resolve()}")
    return image_counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create a YOLO dataset containing only sequences from the "
            "recommended split manifest."
        )
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        default=DEFAULT_SOURCE_ROOT,
        help="Processed UA-DETRAC root containing train/test images and XML.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help="Sequence selection CSV.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="YOLO output directory.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing output directory after source pre-validation.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    convert_dataset(
        source_root=args.source_root,
        manifest_path=args.manifest,
        output_root=args.output,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
