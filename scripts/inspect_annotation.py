import xml.etree.ElementTree as ET
from pathlib import Path

# Search for XML files inside the data directory
DATA_DIR = Path("data")

xml_files = list(DATA_DIR.rglob("*.xml"))

if not xml_files:
    print("No XML files found!")
    exit()

xml_path = xml_files[0]

print("Inspecting:", xml_path)

tree = ET.parse(xml_path)
root = tree.getroot()

print("\nROOT TAG:", root.tag)
print("ROOT ATTRIBUTES:", root.attrib)

print("\nFIRST FEW XML ELEMENTS:")

def inspect(element, depth=0, max_depth=4):
    if depth > max_depth:
        return

    indent = "  " * depth
    print(
        indent,
        element.tag,
        element.attrib
    )

    for child in list(element)[:3]:
        inspect(child, depth + 1, max_depth)

inspect(root)