
#!/usr/bin/env python3
"""
Merge per-camera MediaPipe landmarks using sync_manifest.csv.

Input:
    synchronized/sync_manifest.csv
    cam_1_landmarks.csv
    cam_2_landmarks.csv
    cam_3_landmarks.csv
    cam_4_landmarks.csv

Output:
    synchronized_landmarks.csv
    merge_report.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


CAMERAS = ("cam_1", "cam_2", "cam_3", "cam_4")
EXPECTED_LANDMARKS = 21

LANDMARK_FIELDS = (
    "x_px",
    "y_px",
    "z_normalized",
    "x_normalized",
    "y_normalized",
)


def read_csv(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def load_landmarks(path: Path) -> dict[int, dict[int, dict]]:
    """
    Return:
        frame_number -> landmark_id -> landmark data
    """
    rows = read_csv(path)

    required = {
        "frame_number",
        "timestamp_ns",
        "cfr_ns",
        "session_slot",
        "landmark_id",
        "hand_index",
        *LANDMARK_FIELDS,
    }

    if not rows:
        raise ValueError(f"{path.name}: CSV contains no landmark rows.")

    missing = required - set(rows[0].keys())
    if missing:
        raise ValueError(
            f"{path.name}: missing columns: {sorted(missing)}"
        )

    frames: dict[int, dict[int, dict]] = {}

    for row in rows:
        frame_number = int(row["frame_number"])
        landmark_id = int(row["landmark_id"])

        if not 0 <= landmark_id < EXPECTED_LANDMARKS:
            raise ValueError(
                f"{path.name}: invalid landmark_id={landmark_id}."
            )

        frame = frames.setdefault(frame_number, {})

        if landmark_id in frame:
            raise ValueError(
                f"{path.name}: duplicate landmark {landmark_id} "
                f"in frame {frame_number}."
            )

        frame[landmark_id] = row

    for frame_number, landmarks in frames.items():
        if len(landmarks) != EXPECTED_LANDMARKS:
            raise ValueError(
                f"{path.name}: frame {frame_number} contains "
                f"{len(landmarks)} landmarks instead of "
                f"{EXPECTED_LANDMARKS}."
            )

    return frames


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Merge four camera landmark CSV files."
    )

    parser.add_argument(
        "--landmarks-dir",
        type=Path,
        required=True,
        help="Directory containing cam_N_landmarks.csv files.",
    )

    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="Path to sync_manifest.csv.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory. Defaults to landmarks directory.",
    )

    args = parser.parse_args()

    landmarks_dir = args.landmarks_dir.expanduser().resolve()
    manifest_path = args.manifest.expanduser().resolve()

    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir
        else landmarks_dir
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)

    print("Loading camera landmarks...")

    camera_data = {}

    for camera in CAMERAS:
        path = landmarks_dir / f"{camera}_landmarks.csv"

        if not path.is_file():
            raise FileNotFoundError(path)

        camera_data[camera] = load_landmarks(path)

        print(
            f"  {camera}: "
            f"{len(camera_data[camera])} frames with landmarks"
        )

    manifest_rows = read_csv(manifest_path)

    if not manifest_rows:
        raise ValueError("Synchronization manifest is empty.")

    required_manifest_fields = {
        "sync_index",
        "reference_timestamp_ns",
        "reference_cfr_ns",
        "reference_session_slot",
    }

    for camera in CAMERAS:
        required_manifest_fields.update({
            f"{camera}_frame_index",
            f"{camera}_timestamp_ns",
            f"{camera}_cfr_ns",
            f"{camera}_session_slot",
            f"{camera}_delta_ms",
        })

    missing = required_manifest_fields - set(manifest_rows[0].keys())

    if missing:
        raise ValueError(
            f"Manifest is missing columns: {sorted(missing)}"
        )

    output_path = output_dir / "synchronized_landmarks.csv"

    output_fields = [
        "sync_index",
        "reference_timestamp_ns",
        "camera",
        "source_frame_index",
        "camera_timestamp_ns",
        "camera_cfr_ns",
        "session_slot",
        "delta_ms",
        "frame_detected",
        "hand_index",
        "landmark_id",
        *LANDMARK_FIELDS,
    ]

    total_rows = 0
    missing_detections = {camera: 0 for camera in CAMERAS}
    timestamp_mismatches = []

    print("\nMerging synchronized frames...")

    with output_path.open(
        "w", newline="", encoding="utf-8"
    ) as output_file:

        writer = csv.DictWriter(
            output_file,
            fieldnames=output_fields,
        )
        writer.writeheader()

        for row_number, manifest in enumerate(manifest_rows, start=1):
            sync_index = int(manifest["sync_index"])
            reference_timestamp_ns = int(
                manifest["reference_timestamp_ns"]
            )

            for camera in CAMERAS:
                frame_index = int(
                    manifest[f"{camera}_frame_index"]
                )
                camera_timestamp_ns = int(
                    manifest[f"{camera}_timestamp_ns"]
                )
                camera_cfr_ns = int(manifest[f"{camera}_cfr_ns"])
                session_slot = int(manifest[f"{camera}_session_slot"])
                delta_ms = float(
                    manifest[f"{camera}_delta_ms"]
                )

                frame_landmarks = camera_data[camera].get(
                    frame_index
                )

                detected = frame_landmarks is not None

                if detected:
                    # Check that the source timestamp agrees with
                    # the timestamp recorded in the manifest.
                    actual_timestamp_ns = int(frame_landmarks[0]["timestamp_ns"])
                    actual_cfr_ns = int(frame_landmarks[0]["cfr_ns"])
                    actual_slot = int(frame_landmarks[0]["session_slot"])

                    if (actual_timestamp_ns != camera_timestamp_ns
                            or actual_cfr_ns != camera_cfr_ns
                            or actual_slot != session_slot):
                        timestamp_mismatches.append({
                            "camera": camera,
                            "frame_index": frame_index,
                            "manifest_timestamp_ns": camera_timestamp_ns,
                            "landmark_timestamp_ns": actual_timestamp_ns,
                            "manifest_cfr_ns": camera_cfr_ns,
                            "landmark_cfr_ns": actual_cfr_ns,
                            "manifest_session_slot": session_slot,
                            "landmark_session_slot": actual_slot,
                        })

                else:
                    missing_detections[camera] += 1

                for landmark_id in range(EXPECTED_LANDMARKS):
                    landmark = (
                        frame_landmarks.get(landmark_id)
                        if detected
                        else None
                    )

                    output_row = {
                        "sync_index": sync_index,
                        "reference_timestamp_ns": reference_timestamp_ns,
                        "camera": camera,
                        "source_frame_index": frame_index,
                        "camera_timestamp_ns": camera_timestamp_ns,
                        "camera_cfr_ns": camera_cfr_ns,
                        "session_slot": session_slot,
                        "delta_ms": delta_ms,
                        "frame_detected": int(detected),
                        "hand_index": (
                            landmark["hand_index"]
                            if landmark is not None
                            else ""
                        ),
                        "landmark_id": landmark_id,
                    }

                    for field in LANDMARK_FIELDS:
                        output_row[field] = (
                            landmark[field]
                            if landmark is not None
                            else ""
                        )

                    writer.writerow(output_row)
                    total_rows += 1

            if row_number % 100 == 0:
                print(
                    f"  Processed {row_number}/"
                    f"{len(manifest_rows)} synchronized sets"
                )

    if timestamp_mismatches:
        raise RuntimeError(
            f"Found {len(timestamp_mismatches)} timestamp mismatches. "
            "See merge_report.json."
        )

    report = {
        "manifest": manifest_path.name,
        "synchronized_sets": len(manifest_rows),
        "cameras": list(CAMERAS),
        "expected_landmarks_per_camera": EXPECTED_LANDMARKS,
        "output_rows": total_rows,
        "missing_detections": missing_detections,
        "timestamp_mismatches": timestamp_mismatches,
        "output_csv": output_path.name,
    }

    report_path = output_dir / "merge_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\nMerge completed.")
    print(f"Synchronized sets: {len(manifest_rows)}")
    print(f"Output rows:       {total_rows}")
    print(f"Output CSV:        {output_path}")
    print(f"Report:            {report_path}")

    print("\nMissing detections:")
    for camera, count in missing_detections.items():
        print(f"  {camera}: {count}")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)