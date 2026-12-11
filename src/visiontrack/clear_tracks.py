from pathlib import Path
import pandas as pd


def clean_sequence_tracks(
    csv_path: Path,
    frame_width: int = 960,
    frame_height: int = 540,
    min_frames: int = 8,
    edge_margin: int = 5,
) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["track_id"]).copy()
    df["track_id"] = df["track_id"].astype(int)

    # 1. Confidence-weighted majority class per track_id
    scores = df.groupby(["track_id", "class_name"], as_index=False)["conf"].sum()
    dominant_class = (
        scores.sort_values("conf", ascending=False)
        .drop_duplicates("track_id")
        .set_index("track_id")["class_name"]
    )
    df["stable_class"] = df["track_id"].map(dominant_class)

    # 2. Remove short noise/horizon tracks (< min_frames)
    track_lengths = df.groupby("track_id")["frame"].transform("count")
    df = df[track_lengths >= min_frames].copy()

    # 3. Remove bottom-edge clipped boxes where y2 freezes on exit
    df = df[df["y2"] < (frame_height - edge_margin)].copy()

    # 4. Compute ground-contact point (bottom-center of bounding box)
    df["cx"] = ((df["x1"] + df["x2"]) / 2.0).round(2)
    df["cy"] = df["y2"].round(2)

    return df.sort_values(["track_id", "frame"]).reset_index(drop=True)


def main():
    base_dir = Path("data/tracking_data/bytetrack_test_outputs")
    seq_dirs = sorted(p for p in base_dir.iterdir() if p.is_dir())
    assert seq_dirs, f"No sequence folders found in {base_dir}"

    for seq_dir in seq_dirs:
        raw_csv = seq_dir / "tracks.csv"
        if not raw_csv.exists():
            print(f"Skipping {seq_dir.name}: tracks.csv not found")
            continue

        cleaned_df = clean_sequence_tracks(raw_csv)
        out_csv = seq_dir / "cleaned_tracks.csv"
        cleaned_df.to_csv(out_csv, index=False)

        print(
            f"{seq_dir.name}: {cleaned_df['track_id'].nunique()} clean tracks "
            f"({len(cleaned_df)} rows) -> {out_csv}"
        )


if __name__ == "__main__":
    main()