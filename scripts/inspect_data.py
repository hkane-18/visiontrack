from pathlib import Path
from collections import Counter

ROOT = Path("data/raw")

folders = [
    ROOT / "all_images",
    ROOT / "train" / "annotations",
    ROOT / "test" / "annotations",
]

for folder in folders:
    print(f"\n{'='*55}")
    print(f"FOLDER: {folder}")
    print(f"{'='*55}")

    if not folder.exists():
        print("NOT FOUND")
        continue

    files = [p for p in folder.rglob("*") if p.is_file()]

    print("Total files:", len(files))
    print("Extensions:", Counter(p.suffix.lower() for p in files))

    print("\nFirst 15 files:")
    for p in files[:15]:
        print(p.relative_to(ROOT))