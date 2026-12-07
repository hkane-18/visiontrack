# VisionTrack

## Prepare the recommended UA-DETRAC subset for YOLO

Install the project dependencies, then run from the repository root:

```powershell
python -m pip install -e .
python scripts\apply_selection.py --overwrite
```

The script reads `data\processed\UA-DETRAC\selection_report\recommended_splits.csv`
and converts only its listed sequences. It writes a standard YOLO dataset to
`data\yolo\UA-DETRAC` with `images` and `labels` for train, validation, and
test, plus `data.yaml`. Source files are not moved. `--overwrite` replaces the
existing generated YOLO directory; source sequences are checked before it is
removed.

Validate the generated dataset against the CSV:

```powershell
python scripts\check_frame.py
```

Train with Ultralytics using the generated configuration:

```powershell
yolo detect train model=yolo11n.pt data=data\yolo\UA-DETRAC\data.yaml imgsz=640 epochs=100
```