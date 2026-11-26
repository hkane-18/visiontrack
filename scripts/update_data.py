
from pathlib import Path
import yaml

# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "data" / "yolo" / "UA-DETRAC"

YAML_PATH = DATASET / "data.yaml"

# ==========================================
# CHECK DATASET DIRECTORIES
# ==========================================

required_dirs = [
    DATASET / "images" / "train",
    DATASET / "images" / "val",
    DATASET / "images" / "test",
    DATASET / "labels" / "train",
    DATASET / "labels" / "val",
    DATASET / "labels" / "test",
]

for directory in required_dirs:
    if not directory.exists():
        raise FileNotFoundError(
            f"Dataset directory missing: {directory}"
        )

# ==========================================
# LOAD EXISTING CONFIGURATION
# ==========================================

if not YAML_PATH.exists():
    raise FileNotFoundError(YAML_PATH)

with open(YAML_PATH, "r", encoding="utf-8") as file:
    config = yaml.safe_load(file)

if not isinstance(config, dict) or "names" not in config:
    raise ValueError("Existing YAML has no valid class mapping.")

# Preserve existing class mapping
class_names = config["names"]

# ==========================================
# UPDATE DATASET CONFIGURATION
# ==========================================

config["path"] = str(DATASET.resolve()).replace("\\", "/")

config["train"] = "images/train"
config["val"] = "images/val"
config["test"] = "images/test"

# ==========================================
# SAVE UPDATED YAML
# ==========================================

with open(YAML_PATH, "w", encoding="utf-8") as file:
    yaml.safe_dump(
        config,
        file,
        sort_keys=False
    )

# ==========================================
# DISPLAY RESULT
# ==========================================

print("========== DATA.YAML UPDATED ==========")

print("\nDataset:", DATASET)
print("\nClass mapping:")

for class_id, class_name in class_names.items():
    print(f"{class_id}: {class_name}")

print("\nSplits:")
print("Training:   images/train")
print("Validation: images/val")
print("Testing:    images/test")

print("\nSaved configuration:", YAML_PATH)
