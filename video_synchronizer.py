#!/usr/bin/env python3
"""Synchronize four-camera AVI recordings using the shared CFR session timeline."""
from __future__ import annotations
import argparse, csv, json, statistics, sys
from dataclasses import dataclass
from pathlib import Path
import cv2

@dataclass
class CameraData:
    name: str
    video_path: Path
    csv_path: Path
    source_ns: list[int]
    cfr_ns: list[int]
    slots: list[int]
    frame_count: int
    fps: float
    width: int
    height: int

def read_timestamps(path: Path):
    source, cfr, slots = [], [], []
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"frame_number", "timestamp_ns", "cfr_ns", "session_slot"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path.name}: missing columns {sorted(missing)}")
        for line, row in enumerate(reader, 2):
            try:
                frame_no = int(row["frame_number"])
                source.append(int(row["timestamp_ns"]))
                cfr.append(int(row["cfr_ns"]))
                slots.append(int(row["session_slot"]))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path.name}: invalid data at line {line}") from exc
            if frame_no != len(source) - 1:
                raise ValueError(f"{path.name}: frame_number is not sequential at line {line}")
    if not slots:
        raise ValueError(f"{path.name}: no rows")
    if any(b <= a for a, b in zip(cfr, cfr[1:])) or any(b <= a for a, b in zip(slots, slots[1:])):
        raise ValueError(f"{path.name}: cfr_ns and session_slot must be strictly increasing")
    if any(b < a for a, b in zip(source, source[1:])):
        raise ValueError(f"{path.name}: timestamp_ns must be non-decreasing")
    return source, cfr, slots

def inspect_video(path: Path):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {path}")
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()
    if count <= 0 or width <= 0 or height <= 0:
        raise RuntimeError(f"{path.name}: invalid video metadata")
    return count, fps, width, height

def discover_cameras(folder: Path):
    csv_files = sorted(folder.glob("*_timestamps.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No timestamp CSV files in {folder}")
    cameras = []
    for csv_path in csv_files:
        name = csv_path.name[:-len("_timestamps.csv")]
        video = next((p for p in (folder/f"{name}.avi", folder/f"{name}.mp4") if p.is_file()), None)
        if video is None:
            raise FileNotFoundError(f"No AVI/MP4 video for {name}")
        source, cfr, slots = read_timestamps(csv_path)
        count, fps, width, height = inspect_video(video)
        if count != len(source):
            raise ValueError(f"{name}: video frames={count}, CSV rows={len(source)}")
        cameras.append(CameraData(name, video, csv_path, source, cfr, slots, count, fps, width, height))
    if len(cameras) != 4:
        raise ValueError(f"Expected exactly 4 cameras, found {len(cameras)}")
    return cameras

def match(reference, candidate, tolerance_ns):
    result, j = [], 0
    for ts in reference:
        while j < len(candidate) and candidate[j] < ts - tolerance_ns:
            j += 1
        options = [k for k in (j, j+1) if k < len(candidate)]
        best = min(options, key=lambda k: abs(candidate[k]-ts), default=None)
        if best is not None and abs(candidate[best]-ts) <= tolerance_ns:
            result.append(best)
            j = best + 1
        else:
            result.append(None)
    return result

def main():
    parser = argparse.ArgumentParser(description="Synchronize AVI recordings on the common CFR timeline")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--reference", default="cam_1")
    parser.add_argument("--tolerance-ms", type=float, default=1.0)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    folder = args.input_dir.expanduser().resolve()
    output = args.output_dir.expanduser().resolve() if args.output_dir else folder/"synchronized"
    if not folder.is_dir():
        raise NotADirectoryError(folder)
    if args.tolerance_ms < 0:
        raise ValueError("--tolerance-ms cannot be negative")
    cameras = discover_cameras(folder)
    by_name = {c.name:c for c in cameras}
    if args.reference not in by_name:
        raise ValueError(f"Reference {args.reference!r} not found; cameras: {sorted(by_name)}")
    ref = by_name[args.reference]
    cameras = [ref] + [c for c in cameras if c.name != ref.name]
    tol = round(args.tolerance_ms*1e6)
    matches = {ref.name:list(range(ref.frame_count))}
    for cam in cameras[1:]:
        matches[cam.name] = match(ref.cfr_ns, cam.cfr_ns, tol)
    complete = [i for i in range(ref.frame_count) if all(matches[c.name][i] is not None for c in cameras)]
    if not complete:
        raise RuntimeError("No complete synchronized sets found")
    output.mkdir(parents=True, exist_ok=True)
    manifest = output/"sync_manifest.csv"
    fields = ["sync_index","reference_camera","reference_frame_index","reference_timestamp_ns","reference_cfr_ns","reference_session_slot"]
    for cam in cameras:
        fields += [f"{cam.name}_frame_index",f"{cam.name}_timestamp_ns",f"{cam.name}_cfr_ns",f"{cam.name}_session_slot",f"{cam.name}_delta_ms"]
    with manifest.open("w",newline="",encoding="utf-8-sig") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields); writer.writeheader()
        for sync_i, ref_i in enumerate(complete):
            ref_cfr=ref.cfr_ns[ref_i]
            row={"sync_index":sync_i,"reference_camera":ref.name,"reference_frame_index":ref_i,
                 "reference_timestamp_ns":ref.source_ns[ref_i],"reference_cfr_ns":ref_cfr,
                 "reference_session_slot":ref.slots[ref_i]}
            for cam in cameras:
                idx=ref_i if cam.name==ref.name else matches[cam.name][ref_i]
                assert idx is not None
                row.update({
                    f"{cam.name}_frame_index":idx,
                    f"{cam.name}_timestamp_ns":cam.source_ns[idx],
                    f"{cam.name}_cfr_ns":cam.cfr_ns[idx],
                    f"{cam.name}_session_slot":cam.slots[idx],
                    f"{cam.name}_delta_ms":round((cam.cfr_ns[idx]-ref_cfr)/1e6,6)
                })
            writer.writerow(row)
    fps=ref.fps if ref.fps>0 else 30.0
    outputs={}
    if not args.no_video:
        for cam in cameras:
            indices=[i if cam.name==ref.name else int(matches[cam.name][i]) for i in complete]
            selected=set(indices)
            cap=cv2.VideoCapture(str(cam.video_path))
            target=output/f"{cam.name}_synced.avi"
            writer=cv2.VideoWriter(str(target),cv2.VideoWriter_fourcc(*"MJPG"),fps,(cam.width,cam.height))
            if not cap.isOpened() or not writer.isOpened():
                cap.release(); writer.release()
                raise RuntimeError(f"Cannot create synchronized video for {cam.name}")
            written=0
            try:
                idx=0
                while True:
                    ok,frame=cap.read()
                    if not ok: break
                    if idx in selected: writer.write(frame); written+=1
                    idx+=1
            finally:
                cap.release(); writer.release()
            if written!=len(indices): raise RuntimeError(f"{cam.name}: wrote {written}/{len(indices)} frames")
            outputs[cam.name]={"file":target.name,"frames":written}
    residuals={}
    for cam in cameras:
        values=[(cam.cfr_ns[int(matches[cam.name][i])]-ref.cfr_ns[i])/1e6 for i in complete]
        residuals[cam.name]={"median_ms":statistics.median(values),"max_abs_ms":max(abs(v) for v in values)}
    report={"schema_version":2,"reference_camera":ref.name,"timebase":"CFR session_slot/cfr_ns",
            "tolerance_ms":args.tolerance_ms,"camera_count":len(cameras),"reference_frame_count":ref.frame_count,
            "complete_synchronized_sets":len(complete),"discarded_reference_frames":ref.frame_count-len(complete),
            "video_outputs":outputs,"camera_residuals":residuals,
            "note":"Software alignment on nominal CFR session timeline; does not prove simultaneous sensor exposure."}
    report_path=output/"sync_report.json"
    report_path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"Synchronized sets: {len(complete)}/{ref.frame_count}")
    print(f"Manifest: {manifest}")
    print(f"Report: {report_path}")
    return 0

if __name__=="__main__":
    try: raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}",file=sys.stderr); raise SystemExit(1)
