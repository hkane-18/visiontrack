"""Recommend balanced, sequence-level train/validation/test splits.

Run from the repository root with:
    python scripts/select_sequences.py

The script writes a CSV manifest only; it does not move or copy dataset files.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = ROOT / "data" / "processed" / "UA-DETRAC"


@dataclass
class SequenceInfo:
    name: str
    source_split: str
    frame_count: int
    object_count: int
    class_counts: dict[str, int]
    weather: str
    camera_state: str
    occluded_ratio: float
    mean_density: float

    def features(self) -> dict[str, float]:
        values = {
            "frames": math.log1p(self.frame_count),
            "objects_per_frame": math.log1p(
                self.object_count / self.frame_count
            ),
            "occluded_ratio": self.occluded_ratio,
            "mean_density": self.mean_density,
            f"weather:{self.weather}": 1.0,
            f"camera:{self.camera_state}": 1.0,
        }
        values.update(
            {f"vehicle:{vehicle_type}": 1.0
             for vehicle_type in self.class_counts}
        )
        return values


def read_sequence(xml_path: Path, source_split: str) -> SequenceInfo:
    root = ET.parse(xml_path).getroot()
    sequence_attribute = root.find("sequence_attribute")
    attributes = (
        sequence_attribute.attrib if sequence_attribute is not None else {}
    )

    class_counts: dict[str, int] = {}
    object_count = 0
    occluded_count = 0
    densities: list[float] = []
    frames = root.findall(".//frame")

    for frame in frames:
        density = frame.attrib.get("density")
        if density is not None:
            densities.append(float(density))

        for target in frame.findall("./target_list/target"):
            object_count += 1
            if target.find("occlusion") is not None:
                occluded_count += 1

            target_attribute = target.find("attribute")
            vehicle_type = (
                target_attribute.attrib.get("vehicle_type")
                if target_attribute is not None
                else None
            )
            if vehicle_type:
                class_counts[vehicle_type] = (
                    class_counts.get(vehicle_type, 0) + 1
                )

    if not frames:
        raise ValueError(f"No frames found in annotation: {xml_path}")

    return SequenceInfo(
        name=xml_path.stem,
        source_split=source_split,
        frame_count=len(frames),
        object_count=object_count,
        class_counts=class_counts,
        weather=attributes.get("sence_weather", "unknown"),
        camera_state=attributes.get("camera_state", "unknown"),
        occluded_ratio=occluded_count / object_count if object_count else 0.0,
        mean_density=sum(densities) / len(densities) if densities else 0.0,
    )


def load_sequences(dataset_root: Path) -> tuple[list[SequenceInfo], list[SequenceInfo]]:
    pools = []
    for split in ("train", "test"):
        annotation_dir = dataset_root / split / "annotations"
        if not annotation_dir.is_dir():
            raise FileNotFoundError(
                f"Annotation directory not found: {annotation_dir}"
            )
        annotations = sorted(annotation_dir.glob("*.xml"))
        if not annotations:
            raise FileNotFoundError(
                f"No XML annotations found in: {annotation_dir}"
            )
        pools.append([read_sequence(path, split) for path in annotations])

    train_sequences, test_sequences = pools
    train_names = {sequence.name for sequence in train_sequences}
    test_names = {sequence.name for sequence in test_sequences}
    overlap = train_names & test_names
    if overlap:
        raise ValueError(
            "Sequence names occur in both source splits: "
            + ", ".join(sorted(overlap))
        )
    return train_sequences, test_sequences


def balance_score(
    splits: dict[str, list[SequenceInfo]],
    candidates: list[SequenceInfo],
) -> float:
    """Score how closely each split matches the candidate pool's profile."""
    candidate_features = [sequence.features() for sequence in candidates]
    feature_names = sorted(
        {name for features in candidate_features for name in features}
    )
    if not feature_names:
        return 0.0

    overall_means: dict[str, float] = {}
    overall_variances: dict[str, float] = {}
    for feature_name in feature_names:
        values = [features.get(feature_name, 0.0) for features in candidate_features]
        mean = sum(values) / len(values)
        overall_means[feature_name] = mean
        overall_variances[feature_name] = sum(
            (value - mean) ** 2 for value in values
        ) / len(values)

    score = 0.0
    for sequences in splits.values():
        features = [sequence.features() for sequence in sequences]
        for feature_name in feature_names:
            variance = overall_variances[feature_name]
            if variance == 0.0:
                continue
            mean = sum(
                values.get(feature_name, 0.0) for values in features
            ) / len(features)
            standard_error_squared = variance / len(features)
            score += (
                (mean - overall_means[feature_name]) ** 2
                / standard_error_squared
            )
    return score


def choose_splits(
    train_pool: list[SequenceInfo],
    test_pool: list[SequenceInfo],
    train_count: int,
    validation_count: int,
    test_count: int,
    seed: int,
    trials: int,
) -> dict[str, list[SequenceInfo]]:
    if min(train_count, validation_count, test_count) < 0:
        raise ValueError("Split counts cannot be negative.")
    if train_count == 0 or validation_count == 0 or test_count == 0:
        raise ValueError("Train, validation, and test counts must be positive.")
    if trials < 1:
        raise ValueError("Trials must be at least 1.")

    shortage = max(0, test_count - len(test_pool))
    if len(train_pool) < train_count + validation_count + shortage:
        raise ValueError(
            "Not enough sequences: need "
            f"{train_count + validation_count + shortage} source-train "
            f"sequences and {min(test_count, len(test_pool))} source-test "
            f"sequences, but found {len(train_pool)} and {len(test_pool)}."
        )

    candidates = train_pool + test_pool
    rng = random.Random(seed)
    best_splits: dict[str, list[SequenceInfo]] | None = None
    best_score = math.inf

    for _ in range(trials):
        shuffled_train = train_pool[:]
        shuffled_test = test_pool[:]
        rng.shuffle(shuffled_train)
        rng.shuffle(shuffled_test)

        selected_test = shuffled_test[:test_count]
        train_for_test = max(0, test_count - len(selected_test))
        selected_test.extend(shuffled_train[:train_for_test])

        remaining_train = shuffled_train[train_for_test:]
        split = {
            "train": remaining_train[:train_count],
            "validation": remaining_train[
                train_count:train_count + validation_count
            ],
            "test": selected_test,
        }
        score = balance_score(split, candidates)
        if score < best_score:
            best_score = score
            best_splits = split

    if best_splits is None:
        raise RuntimeError("Could not produce a sequence split.")
    return best_splits


def write_manifest(
    output_path: Path, splits: dict[str, list[SequenceInfo]]
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                "split",
                "sequence",
                "source_split",
                "frames",
                "objects",
                "vehicle_counts",
                "weather",
                "camera_state",
                "occluded_ratio",
                "mean_density",
            ],
        )
        writer.writeheader()
        for split_name in ("train", "validation", "test"):
            for sequence in sorted(
                splits[split_name], key=lambda item: item.name
            ):
                writer.writerow(
                    {
                        "split": split_name,
                        "sequence": sequence.name,
                        "source_split": sequence.source_split,
                        "frames": sequence.frame_count,
                        "objects": sequence.object_count,
                        "vehicle_counts": json.dumps(
                            sequence.class_counts, sort_keys=True
                        ),
                        "weather": sequence.weather,
                        "camera_state": sequence.camera_state,
                        "occluded_ratio": f"{sequence.occluded_ratio:.4f}",
                        "mean_density": f"{sequence.mean_density:.4f}",
                    }
                )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Select balanced sequence-level splits and write a non-destructive "
            "CSV manifest."
        )
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DATASET_ROOT,
        help="Processed dataset root containing train/test/annotations.",
    )
    parser.add_argument("--train-count", type=int, default=36)
    parser.add_argument("--validation-count", type=int, default=9)
    parser.add_argument("--test-count", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--trials",
        type=int,
        default=3000,
        help="Number of candidate splits evaluated for balance.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Manifest path (default: <dataset-root>/selection_report/recommended_splits.csv).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_pool, test_pool = load_sequences(args.dataset_root)
    splits = choose_splits(
        train_pool=train_pool,
        test_pool=test_pool,
        train_count=args.train_count,
        validation_count=args.validation_count,
        test_count=args.test_count,
        seed=args.seed,
        trials=args.trials,
    )
    output_path = args.output or (
        args.dataset_root
        / "selection_report"
        / "recommended_splits.csv"
    )
    write_manifest(output_path, splits)

    train_sourced_test = sum(
        sequence.source_split == "train" for sequence in splits["test"]
    )
    print("Selected sequences:")
    for split_name in ("train", "validation", "test"):
        print(f"  {split_name}: {len(splits[split_name])}")
    print(f"Source sequences: train={len(train_pool)}, test={len(test_pool)}")
    if train_sourced_test:
        print(
            "WARNING: The source test pool is smaller than requested. "
            f"The custom test split includes {train_sourced_test} "
            "sequence(s) from the source training pool; do not treat it as "
            "the untouched official test benchmark."
        )
    print(f"Manifest written to: {output_path.resolve()}")
    print("No images, labels, or annotations were moved.")


if __name__ == "__main__":
    main()