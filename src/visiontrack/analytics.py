import argparse
from pathlib import Path
import cv2
import numpy as np
import pandas as pd


def compute_calibration_free_analytics(
    df: pd.DataFrame,
    fps: float = 25.0,
    frame_height: int = 540,
    window_frames: int = 10,
    ema_span: int = 8,
    tripwire_ratio: float = 0.62,
    zone_top_ratio: float = 0.35,
    stall_dwell_sec: float = 5.0,
) -> tuple[pd.DataFrame, dict]:
    df = df.sort_values(["track_id", "frame"]).copy()

    # Bounding-box dimensions per frame
    df["bbox_w"] = (df["x2"] - df["x1"]).clip(lower=1.0)
    df["bbox_h"] = (df["y2"] - df["y1"]).clip(lower=1.0)

    # 1. Perspective-normalized speed in Body-Lengths per Second (BL/s)
    df["prev_frame"] = df.groupby("track_id")["frame"].shift(window_frames)
    df["prev_cx"] = df.groupby("track_id")["cx"].shift(window_frames)
    df["prev_cy"] = df.groupby("track_id")["cy"].shift(window_frames)

    dt = (df["frame"] - df["prev_frame"]) / fps
    dx = df["cx"] - df["prev_cx"]
    dy = df["cy"] - df["prev_cy"]
    disp_px = np.hypot(dx, dy)

    # Project bounding-box size along the direction of motion so lateral vs. longitudinal
    # movement scales accurately without camera calibration
    cos_t = np.where(disp_px > 0, np.abs(dx) / disp_px, 0.0)
    sin_t = np.where(disp_px > 0, np.abs(dy) / disp_px, 1.0)
    apparent_length_px = (df["bbox_w"] * cos_t) + (df["bbox_h"] * sin_t)

    raw_bls = np.where((dt > 0) & (apparent_length_px > 0), (disp_px / dt) / apparent_length_px, np.nan)
    df["raw_bls"] = raw_bls
    df["speed_bls"] = (
        df.groupby("track_id")["raw_bls"]
        .transform(lambda s: s.bfill().ewm(span=ema_span, adjust=False).mean())
        .round(2)
    )

    # 2. Sudden braking / shockwave detection (>=45% drop from rolling peak BL/s)
    rolling_peak = df.groupby("track_id")["speed_bls"].transform(
        lambda s: s.rolling(window=window_frames, min_periods=3).max()
    )
    df["sudden_brake"] = (rolling_peak > 0.8) & ((rolling_peak - df["speed_bls"]) / rolling_peak >= 0.45)

    # 3. Zone dwell time (seconds spent inside lower-frame active road zone)
    zone_y_min = frame_height * zone_top_ratio
    df["in_zone"] = df["cy"] >= zone_y_min
    df["zone_frames"] = df.groupby("track_id")["in_zone"].transform("cumsum")
    df["dwell_sec"] = (df["zone_frames"] / fps).round(2)
    df["is_stalled"] = (df["dwell_sec"] >= stall_dwell_sec) & (df["speed_bls"] < 0.25)

    # 4. Virtual tripwire line crossings (bidirectional)
    tripwire_y = frame_height * tripwire_ratio
    prev_cy_1 = df.groupby("track_id")["cy"].shift(1)
    crossed_down = (prev_cy_1 < tripwire_y) & (df["cy"] >= tripwire_y)
    crossed_up = (prev_cy_1 >= tripwire_y) & (df["cy"] < tripwire_y)
    df["crossed_line"] = crossed_down | crossed_up

    # Deduplicate so each track counts at most once per crossing event
    first_cross = df[df["crossed_line"]].drop_duplicates("track_id")
    duration_min = max((df["frame"].max() - df["frame"].min()) / (fps * 60.0), 1e-3)

    summary = {
        "total_tracks": int(df["track_id"].nunique()),
        "line_crossings": int(len(first_cross)),
        "flow_veh_per_min": round(len(first_cross) / duration_min, 1),
        "class_counts": first_cross["stable_class"].value_counts().to_dict(),
        "mean_speed_bls": round(float(df["speed_bls"].mean()), 2),
        "brake_events": int(df[df["sudden_brake"]]["track_id"].nunique()),
        "stalled_vehicles": int(df[df["is_stalled"]]["track_id"].nunique()),
        "tripwire_y": int(tripwire_y),
        "zone_y_min": int(zone_y_min),
    }
    return df, summary


def render_analytics_video(
    video_path: Path,
    analytics_df: pd.DataFrame,
    summary: dict,
    out_video_path: Path,
) -> None:
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = cv2.VideoWriter(
        str(out_video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )

    grouped = {frame: grp for frame, grp in analytics_df.groupby("frame")}
    tripwire_y = summary["tripwire_y"]
    zone_y_min = summary["zone_y_min"]
    cumulative_crossings = 0

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # Draw active zone boundary & virtual tripwire
        cv2.line(frame, (0, zone_y_min), (width, zone_y_min), (180, 180, 180), 1)
        cv2.line(frame, (0, tripwire_y), (width, tripwire_y), (0, 215, 255), 2)

        if frame_idx in grouped:
            for row in grouped[frame_idx].itertuples():
                if row.crossed_line:
                    cumulative_crossings += 1

                x1, y1, x2, y2 = int(row.x1), int(row.y1), int(row.x2), int(row.y2)

                # Color-code status: Red = Sudden Brake, Orange = Stalled/Queue, Green = Normal
                if row.sudden_brake:
                    color = (0, 0, 255)
                    tag = "BRAKE"
                elif row.is_stalled:
                    color = (0, 140, 255)
                    tag = f"DWELL {row.dwell_sec:.1f}s"
                else:
                    color = (0, 220, 120)
                    tag = f"{row.speed_bls:.2f} BL/s"

                label = f"ID:{row.track_id} {row.stable_class} | {tag}"
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    frame, label, (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2,
                )

        # Top-left HUD overlay
        hud = f"Tripwire Count: {cumulative_crossings} | Flow: {summary['flow_veh_per_min']} veh/min"
        cv2.rectangle(frame, (10, 10), (470, 42), (20, 20, 20), -1)
        cv2.putText(frame, hud, (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        writer.write(frame)
        frame_idx += 1

    cap.release()
    writer.release()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/tracking_data/bytetrack_test_outputs")
    parser.add_argument("--seq", default=None, help="Process a single sequence (default: all)")
    parser.add_argument("--no_video", action="store_true", help="Skip rendering MP4 overlays")
    args = parser.parse_args()

    base_dir = Path(args.data_dir)
    seq_dirs = [base_dir / args.seq] if args.seq else sorted(p for p in base_dir.iterdir() if p.is_dir())
    assert seq_dirs, f"No sequence directories found in {base_dir}"

    for seq_dir in seq_dirs:
        cleaned_csv = seq_dir / "cleaned_tracks.csv"
        if not cleaned_csv.exists():
            print(f"Skipping {seq_dir.name}: missing cleaned_tracks.csv")
            continue

        video_matches = [p for p in seq_dir.glob(f"{seq_dir.name}.*") if p.suffix.lower() in {".avi", ".mp4"}]
        fps, height = 25.0, 540
        if video_matches:
            cap = cv2.VideoCapture(str(video_matches[0]))
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 540
            cap.release()

        df = pd.read_csv(cleaned_csv)
        analytics_df, summary = compute_calibration_free_analytics(df, fps=fps, frame_height=height)

        out_csv = seq_dir / "analytics.csv"
        analytics_df.to_csv(out_csv, index=False)

        print(f"\n=== {seq_dir.name} ===")
        print(f"Tracks: {summary['total_tracks']} | Line Crossings: {summary['line_crossings']} ({summary['flow_veh_per_min']} veh/min)")
        print(f"Class Breakdown: {summary['class_counts']}")
        print(f"Mean Velocity: {summary['mean_speed_bls']} BL/s | Sudden Brakes: {summary['brake_events']} | Stalled (>5s): {summary['stalled_vehicles']}")

        if video_matches and not args.no_video:
            out_video = seq_dir / f"{seq_dir.name}_analytics.mp4"
            render_analytics_video(video_matches[0], analytics_df, summary, out_video)
            print(f"Saved video -> {out_video}")


if __name__ == "__main__":
    main()