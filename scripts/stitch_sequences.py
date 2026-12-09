import argparse
import re
from collections import defaultdict
from pathlib import Path
import cv2


def stitch_sequences(
    images_dir: Path,
    output_dir: Path,
    sequences: list[str] | None = None,
    fps: int = 25,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    pattern = re.compile(r"^(MVI_\d+)_img(\d+)\.(jpg|jpeg|png)$", re.IGNORECASE)

    grouped: dict[str, list[tuple[int, Path]]] = defaultdict(list)
    for img_path in images_dir.iterdir():
        match = pattern.match(img_path.name)
        if not match:
            continue
        seq_name, frame_num = match.group(1), int(match.group(2))
        if sequences and seq_name not in sequences:
            continue
        grouped[seq_name].append((frame_num, img_path))

    if not grouped:
        raise FileNotFoundError(f"No matching MVI_XXXXX_imgYYYYY frames found in {images_dir}")

    for seq_name, frames in sorted(grouped.items()):
        frames.sort(key=lambda x: x[0])
        first_frame = cv2.imread(str(frames[0][1]))
        if first_frame is None:
            raise ValueError(f"Failed to read image: {frames[0][1]}")
        height, width = first_frame.shape[:2]

        out_path = output_dir / f"{seq_name}.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))

        for _, frame_path in frames:
            img = cv2.imread(str(frame_path))
            if img is not None:
                writer.write(img)

        writer.release()
        print(f"Stitched {seq_name}: {len(frames)} frames -> {out_path} ({width}x{height} @ {fps} FPS)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stitch UA-DETRAC image sequences into MP4 clips.")
    parser.add_argument("--images-dir", type=Path, required=True, help="Directory with MVI_XXXXX_imgYYYYY frames")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory to write stitched .mp4 clips")
    parser.add_argument("--sequences", nargs="*", default=None, help="Specific MVI sequence IDs (e.g., MVI_39031)")
    parser.add_argument("--fps", type=int, default=25, help="Output video frame rate (default: 25)")
    args = parser.parse_args()

    stitch_sequences(args.images_dir, args.output_dir, args.sequences, args.fps)


if __name__ == "__main__":
    main()