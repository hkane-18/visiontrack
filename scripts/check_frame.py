
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Change these if the selected image is different
SEQUENCE = "MVI_20011"
FRAME_NUM = "1"

XML_PATH = (
    ROOT / "data/processed/UA-DETRAC/train/annotations"
    / f"{SEQUENCE}.xml"
)

tree = ET.parse(XML_PATH)
root = tree.getroot()

frame = root.find(f".//frame[@num='{FRAME_NUM}']")

if frame is None:
    print("Frame not found!")
    exit()

target_list = frame.find("target_list")

if target_list is None:
    print("No target list found!")
    exit()

targets = target_list.findall("target")

print("Sequence:", SEQUENCE)
print("Frame:", FRAME_NUM)
print("Annotated objects:", len(targets))

for target in targets:

    box = target.find("box")
    attr = target.find("attribute")

    print("\nTarget ID:", target.attrib.get("id"))

    if box is not None:
        print("Bounding box:", box.attrib)

    if attr is not None:
        print("Vehicle type:", attr.attrib.get("vehicle_type"))

# Sequence-level ignored regions
ignored = root.findall(".//ignored_region/box")

print("\nIgnored regions:", len(ignored))

for box in ignored:
    print(box.attrib)
