from pathlib import Path
import shutil
import sys

# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

IMAGE_ROOT = ROOT / "data" / "raw" / "all_images" / "DETRAC-Images"

TRAIN_XML_ROOT = ROOT / "data" / "raw" / "train" / "annotations"
TEST_XML_ROOT = ROOT / "data" / "raw" / "test" / "annotations"

OUTPUT_ROOT = ROOT / "data" / "processed" / "UA-DETRAC"

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp"
}


# --------------------------------------------------
# VALIDATION
# --------------------------------------------------

for path in [IMAGE_ROOT, TRAIN_XML_ROOT, TEST_XML_ROOT]:
    if not path.is_dir():
        sys.exit(f"ERROR: Directory not found: {path}")

train_xmls = [
    p for p in TRAIN_XML_ROOT.rglob("*")
    if p.is_file() and p.suffix.lower() == ".xml"
]

test_xmls = [
    p for p in TEST_XML_ROOT.rglob("*")
    if p.is_file() and p.suffix.lower() == ".xml"
]

if not train_xmls or not test_xmls:
    sys.exit(
        f"ERROR: XML files not found.\n"
        f"Train XML count: {len(train_xmls)}\n"
        f"Test XML count: {len(test_xmls)}"
    )

print("TRAIN XML files:", len(train_xmls))
print("TEST XML files:", len(test_xmls))


# --------------------------------------------------
# INDEX IMAGE SEQUENCE FOLDERS
# --------------------------------------------------

image_folders = {}

for folder in IMAGE_ROOT.rglob("*"):
    if folder.is_dir():
        image_folders.setdefault(folder.name, []).append(folder)


# --------------------------------------------------
# MATCH XML FILES WITH IMAGE SEQUENCES
# --------------------------------------------------

def prepare_split(xml_files, split):

    matches = []
    missing = []
    ambiguous = []

    for xml_file in xml_files:

        sequence_name = xml_file.stem

        candidates = image_folders.get(sequence_name, [])

        # Keep only directories containing image files
        candidates = [
            folder for folder in candidates
            if any(
                p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
                for p in folder.rglob("*")
            )
        ]

        if len(candidates) == 0:
            missing.append(sequence_name)
            continue

        if len(candidates) > 1:
            ambiguous.append(sequence_name)
            continue

        matches.append((xml_file, candidates[0]))

    return matches, missing, ambiguous


train_matches, train_missing, train_ambiguous = (
    prepare_split(train_xmls, "TRAIN")
)

test_matches, test_missing, test_ambiguous = (
    prepare_split(test_xmls, "TEST")
)


# --------------------------------------------------
# PRE-FLIGHT CHECK
# --------------------------------------------------

print("\n========== MATCHING REPORT ==========")

print("Train matches:", len(train_matches))
print("Test matches:", len(test_matches))

print("Train missing:", train_missing)
print("Test missing:", test_missing)

print("Train ambiguous:", train_ambiguous)
print("Test ambiguous:", test_ambiguous)

if (
    train_missing or test_missing
    or train_ambiguous or test_ambiguous
):
    sys.exit(
        "\nERROR: Some sequences could not be matched safely. "
        "No files have been copied. Inspect the report."
    )

if not train_matches or not test_matches:
    sys.exit("ERROR: One or both splits have no matched sequences.")


# --------------------------------------------------
# CHECK FOR OVERLAPPING SEQUENCES
# --------------------------------------------------

train_names = {xml.stem for xml, _ in train_matches}
test_names = {xml.stem for xml, _ in test_matches}

overlap = train_names.intersection(test_names)

if overlap:
    sys.exit(f"ERROR: Train/test sequence overlap: {overlap}")


# --------------------------------------------------
# COPY DATASET
# --------------------------------------------------

def copy_split(matches, split):

    image_dest = OUTPUT_ROOT / split / "images"
    annotation_dest = OUTPUT_ROOT / split / "annotations"

    image_dest.mkdir(parents=True, exist_ok=True)
    annotation_dest.mkdir(parents=True, exist_ok=True)

    total_images = 0

    for xml_file, image_folder in matches:

        destination = image_dest / image_folder.name

        shutil.copytree(
            image_folder,
            destination,
            dirs_exist_ok=True
        )

        shutil.copy2(
            xml_file,
            annotation_dest / xml_file.name
        )

        total_images += sum(
            1 for p in destination.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )

    return total_images


train_count = copy_split(train_matches, "train")
test_count = copy_split(test_matches, "test")


# --------------------------------------------------
# FINAL VERIFICATION
# --------------------------------------------------

print("\n========== FINAL DATASET REPORT ==========")

for split in ["train", "test"]:

    split_path = OUTPUT_ROOT / split

    xml_count = len(
        list((split_path / "annotations").glob("*.xml"))
    )

    image_count = sum(
        1 for p in (split_path / "images").rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    sequence_count = len(
        [p for p in (split_path / "images").iterdir() if p.is_dir()]
    )

    print(f"\n{split.upper()}")
    print("Sequences:", sequence_count)
    print("XML files:", xml_count)
    print("Images:", image_count)

    if sequence_count != xml_count:
        sys.exit(f"ERROR: {split} verification failed!")

print("\nSUCCESS: UA-DETRAC organization completed.")
print("Output:", OUTPUT_ROOT)