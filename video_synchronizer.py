#!/usr/bin/env python3
"""
Synchronize videos from multiple cameras using host-side timestamps.

Expected input files in one directory:
    cam_1.mp4
    cam_1_timestamps.csv
    cam_2.mp4
    cam_2_timestamps.csv
    ...

CSV format:
    frame_number,timestamp_ns

The CSV row order is treated as the video frame order. The frame_number
column is informational and may contain -1 (for live OpenCV streams).

Outputs:
    <output-dir>/sync_manifest.csv
    <output-dir>/sync_report.json
    <output-dir>/<camera>_synced.mp4   (unless --no-video is specified)
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2


@dataclass
class CameraData:
    name: str
    video_path: Path
    csv_path: Path
    timestamps_ns: list[int]
    frame_count: int
    fps: float
    width: int
    height: int


def read_timestamps(csv_path: Path) -> list[int]:
    timestamps: list[int] = []

    with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "timestamp_ns" not in reader.fieldnames:
            raise ValueError(
                f"{csv_path.name}: CSV must contain a 'timestamp_ns' column."
            )

        for row_number, row in enumerate(reader, start=2):
            value = row.get("timestamp_ns")
            try:
                timestamp = int(value)
            except (TypeError, ValueError):
                raise ValueError(
                    f"{csv_path.name}: invalid timestamp_ns at CSV line {row_number}: {value!r}"
                )
            timestamps.append(timestamp)

    if not timestamps:
        raise ValueError(f"{csv_path.name}: no timestamp rows found.")

    for i in range(1, len(timestamps)):
        if timestamps[i] <= timestamps[i - 1]:
            raise ValueError(
                f"{csv_path.name}: timestamps must be strictly increasing. "
                f"Problem near data rows {i} and {i + 1}."
            )

    return timestamps


def inspect_video(video_path: Path) -> tuple[int, float, int, int]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    reported_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    if reported_count <= 0:
        raise RuntimeError(
            f"{video_path.name}: OpenCV returned an invalid frame count ({reported_count})."
        )
    if width <= 0 or height <= 0:
        raise RuntimeError(f"{video_path.name}: invalid frame dimensions.")

    return reported_count, fps, width, height


def discover_cameras(input_dir: Path) -> list[CameraData]:
    csv_files = sorted(input_dir.glob("*_timestamps.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"No '*_timestamps.csv' files found in: {input_dir}"
        )

    cameras: list[CameraData] = []
    for csv_path in csv_files:
        name = csv_path.name[: -len("_timestamps.csv")]
        video_path = input_dir / f"{name}.mp4"
        if not video_path.exists():
            raise FileNotFoundError(
                f"Found {csv_path.name}, but matching video {video_path.name} is missing."
            )

        timestamps = read_timestamps(csv_path)
        frame_count, fps, width, height = inspect_video(video_path)

        if len(timestamps) != frame_count:
            raise ValueError(
                f"{name}: number of timestamp rows ({len(timestamps)}) "
                f"does not match video frame count ({frame_count}). "
                "Cannot safely map CSV rows to video frames."
            )

        cameras.append(
            CameraData(
                name=name,
                video_path=video_path,
                csv_path=csv_path,
                timestamps_ns=timestamps,
                frame_count=frame_count,
                fps=fps,
                width=width,
                height=height,
            )
        )

    if len(cameras) < 2:
        raise ValueError("At least two camera video/CSV pairs are required.")

    return cameras


def match_to_reference(
    reference_timestamps: list[int],
    camera_timestamps: list[int],
    tolerance_ns: int,
) -> list[Optional[int]]:
    """
    Match each reference frame to at most one frame from another camera.

    The matching is chronological and one-to-one. For each reference timestamp,
    the algorithm discards camera frames that are too early, then compares the
    current candidate and its immediate successor. The closest candidate is
    selected if it falls within tolerance. The pointer only moves forward.
    """
    matches: list[Optional[int]] = []
    j = 0
    n = len(camera_timestamps)

    for ref_ts in reference_timestamps:
        while j < n and camera_timestamps[j] < ref_ts - tolerance_ns:
            j += 1

        best_index: Optional[int] = None
        best_delta: Optional[int] = None

        for candidate in (j, j + 1):
            if candidate >= n:
                continue
            delta = abs(camera_timestamps[candidate] - ref_ts)
            if best_delta is None or delta < best_delta:
                best_delta = delta
                best_index = candidate

        if best_index is not None and best_delta is not None and best_delta <= tolerance_ns:
            matches.append(best_index)
            j = best_index + 1
        else:
            matches.append(None)

    return matches


def write_manifest(
    output_path: Path,
    reference: CameraData,
    cameras: list[CameraData],
    matches_by_camera: dict[str, list[Optional[int]]],
    complete_reference_indices: list[int],
) -> None:
    fieldnames = ["sync_index", "reference_camera", "reference_frame_index", "reference_timestamp_ns"]
    for camera in cameras:
        fieldnames.extend(
            [
                f"{camera.name}_frame_index",
                f"{camera.name}_timestamp_ns",
                f"{camera.name}_delta_ms",
            ]
        )

    with output_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for sync_index, ref_index in enumerate(complete_reference_indices):
            ref_ts = reference.timestamps_ns[ref_index]
            row = {
                "sync_index": sync_index,
                "reference_camera": reference.name,
                "reference_frame_index": ref_index,
                "reference_timestamp_ns": ref_ts,
            }

            for camera in cameras:
                if camera.name == reference.name:
                    matched_index = ref_index
                else:
                    matched_index = matches_by_camera[camera.name][ref_index]

                assert matched_index is not None
                cam_ts = camera.timestamps_ns[matched_index]
                row[f"{camera.name}_frame_index"] = matched_index
                row[f"{camera.name}_timestamp_ns"] = cam_ts
                row[f"{camera.name}_delta_ms"] = round((cam_ts - ref_ts) / 1_000_000, 6)

            writer.writerow(row)


def write_synchronized_video(
    camera: CameraData,
    selected_frame_indices: list[int],
    output_path: Path,
    output_fps: float,
) -> int:
    """Decode sequentially and write only the selected source frames."""
    selected = set(selected_frame_indices)
    cap = cv2.VideoCapture(str(camera.video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot reopen video: {camera.video_path}")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        str(output_path), fourcc, output_fps, (camera.width, camera.height)
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot create output video: {output_path}")

    written = 0
    frame_index = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_index in selected:
                writer.write(frame)
                written += 1
            frame_index += 1
    finally:
        cap.release()
        writer.release()

    if written != len(selected_frame_indices):
        raise RuntimeError(
            f"{camera.name}: wrote {written} frames, expected {len(selected_frame_indices)}. "
            "The video may be damaged or its reported frame count may be inaccurate."
        )

    return written


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Synchronize camera MP4 videos using per-frame timestamp CSV files."
    )
    parser.add_argument(
        "--input-dir",
        required=True,
        type=Path,
        help="Folder containing cam_N.mp4 and cam_N_timestamps.csv pairs.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output folder. Default: <input-dir>/synchronized",
    )
    parser.add_argument(
        "--reference",
        type=str,
        default=None,
        help="Reference camera name, e.g. cam_1. Default: first camera alphabetically.",
    )
    parser.add_argument(
        "--tolerance-ms",
        type=float,
        default=20.0,
        help="Maximum allowed timestamp difference in milliseconds (default: 20).",
    )
    parser.add_argument(
        "--no-video",
        action="store_true",
        help="Create manifest and report only; do not render synchronized MP4 files.",
    )
    args = parser.parse_args()

    input_dir = args.input_dir.expanduser().resolve()
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir
        else input_dir / "synchronized"
    )

    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input directory does not exist: {input_dir}")
    if args.tolerance_ms <= 0:
        raise ValueError("--tolerance-ms must be greater than zero.")

    cameras = discover_cameras(input_dir)

    if args.reference:
        reference_candidates = [c for c in cameras if c.name == args.reference]
        if not reference_candidates:
            available = ", ".join(c.name for c in cameras)
            raise ValueError(
                f"Reference camera '{args.reference}' not found. Available: {available}"
            )
        reference = reference_candidates[0]
    else:
        reference = cameras[0]

    # Put the reference camera first in the output manifest.
    cameras = [reference] + [c for c in cameras if c.name != reference.name]

    tolerance_ns = int(args.tolerance_ms * 1_000_000)
    matches_by_camera: dict[str, list[Optional[int]]] = {
        reference.name: list(range(reference.frame_count))
    }

    for camera in cameras:
        if camera.name == reference.name:
            continue
        matches_by_camera[camera.name] = match_to_reference(
            reference.timestamps_ns, camera.timestamps_ns, tolerance_ns
        )

    complete_reference_indices = [
        i
        for i in range(reference.frame_count)
        if all(
            matches_by_camera[camera.name][i] is not None
            for camera in cameras
        )
    ]

    if not complete_reference_indices:
        raise RuntimeError(
            "No complete synchronized frame sets were found. "
            "Try increasing --tolerance-ms after checking the timestamp diagnostics."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "sync_manifest.csv"
    report_path = output_dir / "sync_report.json"

    write_manifest(
        manifest_path,
        reference,
        cameras,
        matches_by_camera,
        complete_reference_indices,
    )

    ref_deltas = [
        reference.timestamps_ns[i + 1] - reference.timestamps_ns[i]
        for i in range(len(reference.timestamps_ns) - 1)
    ]
    output_fps = (
        1_000_000_000 / statistics.median(ref_deltas)
        if ref_deltas
        else (reference.fps if reference.fps > 0 else 30.0)
    )

    video_outputs: dict[str, int] = {}
    if not args.no_video:
        for camera in cameras:
            if camera.name == reference.name:
                selected_indices = complete_reference_indices
            else:
                selected_indices = [
                    matches_by_camera[camera.name][i]
                    for i in complete_reference_indices
                ]
                # All rows are complete, so None cannot occur here.
                selected_indices = [int(x) for x in selected_indices if x is not None]

            output_video = output_dir / f"{camera.name}_synced.mp4"
            written = write_synchronized_video(
                camera, selected_indices, output_video, output_fps
            )
            video_outputs[camera.name] = written

    camera_report = {}
    for camera in cameras:
        if camera.name == reference.name:
            deltas_ms = [0.0] * len(complete_reference_indices)
            matched_count = camera.frame_count
        else:
            deltas_ms = [
                (
                    camera.timestamps_ns[matches_by_camera[camera.name][i]]
                    - reference.timestamps_ns[i]
                )
                / 1_000_000
                for i in complete_reference_indices
            ]
            matched_count = sum(
                x is not None for x in matches_by_camera[camera.name]
            )

        camera_report[camera.name] = {
            "video": camera.video_path.name,
            "timestamps_csv": camera.csv_path.name,
            "video_frames": camera.frame_count,
            "timestamp_rows": len(camera.timestamps_ns),
            "matched_to_reference": matched_count,
            "included_in_complete_sets": len(complete_reference_indices),
            "delta_ms_min": min(deltas_ms) if deltas_ms else None,
            "delta_ms_median": statistics.median(deltas_ms) if deltas_ms else None,
            "delta_ms_max": max(deltas_ms) if deltas_ms else None,
        }

    report = {
        "reference_camera": reference.name,
        "tolerance_ms": args.tolerance_ms,
        "input_camera_count": len(cameras),
        "reference_frame_count": reference.frame_count,
        "complete_synchronized_sets": len(complete_reference_indices),
        "discarded_reference_frames": reference.frame_count - len(complete_reference_indices),
        "output_fps": round(output_fps, 6),
        "video_outputs": video_outputs,
        "cameras": camera_report,
        "note": (
            "Software alignment based on supplied host-side timestamps. "
            "This does not prove simultaneous sensor exposure."
        ),
    }

    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\nSynchronization completed.")
    print(f"Reference camera: {reference.name}")
    print(f"Cameras detected: {len(cameras)}")
    print(f"Complete synchronized sets: {len(complete_reference_indices)}")
    print(
        f"Reference frames not included: "
        f"{reference.frame_count - len(complete_reference_indices)}"
    )
    print(f"Tolerance: {args.tolerance_ms:.3f} ms")
    print(f"Output FPS: {output_fps:.3f}")
    print(f"Manifest: {manifest_path}")
    print(f"Report:   {report_path}")
    if not args.no_video:
        print(f"Synchronized videos: {output_dir}")

    print("\nPer-camera timestamp residuals relative to reference:")
    for name, data in camera_report.items():
        print(
            f"  {name}: matched={data['matched_to_reference']}, "
            f"delta median={data['delta_ms_median']:.3f} ms, "
            f"range=[{data['delta_ms_min']:.3f}, {data['delta_ms_max']:.3f}] ms"
        )

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
