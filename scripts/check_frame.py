"""Validate a generated YOLO dataset against its selection manifest."""

from __future__ import annotations

import argparse
from pathlib import Path

from convert_to_yolo import (
    DEFAULT_MANIFEST,
    DEFAULT_OUTPUT_ROOT,
    load_manifest,
    validate_dataset,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check YOLO images and labels against the split manifest."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help="Sequence selection CSV.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="YOLO dataset directory to validate.",
    )
    args = parser.parse_args()

    selections = load_manifest(args.manifest)
    counts = validate_dataset(args.dataset, selections)
    for split, count in counts.items():
        print(f"{split}: {count} images and matching labels")
    print(f"Dataset validation successful: {args.dataset.resolve()}")


if __name__ == "__main__":
    main()
