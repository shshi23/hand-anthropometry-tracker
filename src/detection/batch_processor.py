
#!/usr/bin/env python3
"""
Batch extraction of MediaPipe Hand landmarks from multiple camera videos.

Input:
    cam_1.mp4
    cam_1_timestamps.csv
    cam_2.mp4
    cam_2_timestamps.csv
    ...

Output:
    cam_1_landmarks.csv
    cam_2_landmarks.csv
    ...
    processing_report.json

Timestamp CSV rows are mapped to video frames by row order.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import mediapipe as mp


def read_timestamps(csv_path: Path) -> list[int]:
    """Read source timestamps in nanoseconds, preserving CSV row order."""
    timestamps: list[int] = []

    with csv_path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)

        if not reader.fieldnames or "timestamp_ns" not in reader.fieldnames:
            raise ValueError(
                f"{csv_path.name}: missing 'timestamp_ns' column."
            )

        for line_number, row in enumerate(reader, start=2):
            try:
                timestamp = int(row["timestamp_ns"])
            except (TypeError, ValueError):
                raise ValueError(
                    f"{csv_path.name}: invalid timestamp at line "
                    f"{line_number}: {row.get('timestamp_ns')!r}"
                )

            if timestamps and timestamp <= timestamps[-1]:
                raise ValueError(
                    f"{csv_path.name}: timestamps are not strictly "
                    f"increasing near line {line_number}."
                )

            timestamps.append(timestamp)

    if not timestamps:
        raise ValueError(f"{csv_path.name}: no timestamps found.")

    return timestamps


def process_camera(
    video_path: Path,
    timestamps_path: Path,
    output_path: Path,
    model_path: Path,
    min_detection_confidence: float,
    min_presence_confidence: float,
    min_tracking_confidence: float,
) -> dict:
    """Extract 21 landmarks from every frame where a hand is detected."""

    timestamps_ns = read_timestamps(timestamps_path)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))

    if frame_count != len(timestamps_ns):
        cap.release()
        raise ValueError(
            f"{video_path.name}: video has {frame_count} frames, "
            f"but timestamp CSV has {len(timestamps_ns)} rows."
        )

    if not model_path.is_file():
        cap.release()
        raise FileNotFoundError(f"MediaPipe model not found: {model_path}")

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(model_path)
        ),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=min_detection_confidence,
        min_hand_presence_confidence=min_presence_confidence,
        min_tracking_confidence=min_tracking_confidence,
    )

    output_fields = [
        "frame_number",
        "timestamp_ms",
        "timestamp_ns",
        "hand_index",
        "landmark_id",
        "x_px",
        "y_px",
        "z_normalized",
        "x_normalized",
        "y_normalized",
    ]

    processed_frames = 0
    detected_frames = 0
    landmark_rows = 0
    previous_timestamp_ms = -1

    output_path.parent.mkdir(parents=True, exist_ok=True)

    landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)

    try:
        with output_path.open(
            "w", newline="", encoding="utf-8"
        ) as output_file:
            writer = csv.DictWriter(
                output_file,
                fieldnames=output_fields,
            )
            writer.writeheader()

            frame_number = 0

            while True:
                success, frame = cap.read()
                if not success:
                    break

                timestamp_ns = timestamps_ns[frame_number]

                # MediaPipe VIDEO mode requires strictly increasing
                # timestamps in milliseconds.
                timestamp_ms = round(
                    (timestamp_ns - timestamps_ns[0]) / 1_000_000
                )
                timestamp_ms = max(
                    timestamp_ms,
                    previous_timestamp_ms + 1,
                )
                previous_timestamp_ms = timestamp_ms

                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB,
                )

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame,
                )

                result = landmarker.detect_for_video(
                    mp_image,
                    timestamp_ms,
                )

                processed_frames += 1

                if result.hand_landmarks:
                    detected_frames += 1

                    for hand_index, hand_landmarks in enumerate(
                        result.hand_landmarks
                    ):
                        for landmark_id, landmark in enumerate(
                            hand_landmarks
                        ):
                            writer.writerow({
                                "frame_number": frame_number,
                                "timestamp_ms": timestamp_ms,
                                "timestamp_ns": timestamp_ns,
                                "hand_index": hand_index,
                                "landmark_id": landmark_id,
                                "x_px": round(landmark.x * width, 3),
                                "y_px": round(landmark.y * height, 3),
                                "z_normalized": round(landmark.z, 6),
                                "x_normalized": round(landmark.x, 6),
                                "y_normalized": round(landmark.y, 6),
                            })
                            landmark_rows += 1

                frame_number += 1

                if frame_number % 100 == 0:
                    print(
                        f"  {video_path.name}: "
                        f"{frame_number}/{frame_count} frames processed"
                    )

    finally:
        landmarker.close()
        cap.release()

    if processed_frames != frame_count:
        raise RuntimeError(
            f"{video_path.name}: processed {processed_frames} frames, "
            f"expected {frame_count}."
        )

    return {
        "video": video_path.name,
        "timestamps_csv": timestamps_path.name,
        "output_csv": output_path.name,
        "video_frames": frame_count,
        "processed_frames": processed_frames,
        "detected_frames": detected_frames,
        "frames_without_detection": frame_count - detected_frames,
        "landmark_rows": landmark_rows,
        "width": width,
        "height": height,
        "source_fps": fps,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Batch MediaPipe Hand landmark extraction."
    )

    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Directory with camera videos and timestamp CSV files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory. Default: data/processed/<recording-name>.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/hand_landmarker.task"),
        help="Path to hand_landmarker.task.",
    )
    parser.add_argument(
        "--min-detection-confidence",
        type=float,
        default=0.5,
    )
    parser.add_argument(
        "--min-presence-confidence",
        type=float,
        default=0.5,
    )
    parser.add_argument(
        "--min-tracking-confidence",
        type=float,
        default=0.5,
    )

    args = parser.parse_args()

    input_dir = args.input_dir.expanduser().resolve()
    model_path = args.model.expanduser().resolve()

    if not input_dir.is_dir():
        raise NotADirectoryError(
            f"Input directory does not exist: {input_dir}"
        )

    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir
        else Path("data/processed") / input_dir.name
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp_files = sorted(
        input_dir.glob("*_timestamps.csv")
    )

    if not timestamp_files:
        raise FileNotFoundError(
            f"No '*_timestamps.csv' files found in {input_dir}"
        )

    reports = {}

    print(f"\nInput directory:  {input_dir}")
    print(f"Output directory: {output_dir}")
    print(f"MediaPipe model:  {model_path}")
    print(f"Cameras found:    {len(timestamp_files)}\n")

    for timestamps_path in timestamp_files:
        camera_name = timestamps_path.name[
            :-len("_timestamps.csv")
        ]
        video_path = input_dir / f"{camera_name}.mp4"
        output_path = output_dir / f"{camera_name}_landmarks.csv"

        if not video_path.is_file():
            raise FileNotFoundError(
                f"Video for {camera_name} not found: {video_path}"
            )

        print(f"Processing {camera_name}...")

        report = process_camera(
            video_path=video_path,
            timestamps_path=timestamps_path,
            output_path=output_path,
            model_path=model_path,
            min_detection_confidence=args.min_detection_confidence,
            min_presence_confidence=args.min_presence_confidence,
            min_tracking_confidence=args.min_tracking_confidence,
        )

        reports[camera_name] = report

        print(
            f"  Done: {report['processed_frames']} frames, "
            f"{report['detected_frames']} with hand, "
            f"{report['landmark_rows']} landmark rows.\n"
        )

    report_path = output_dir / "processing_report.json"
    report_path.write_text(
        json.dumps(reports, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("Batch processing completed.")
    print(f"Results: {output_dir}")
    print(f"Report:  {report_path}")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)