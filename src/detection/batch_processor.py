#!/usr/bin/env python3
"""Batch MediaPipe Hand landmark extraction for AVI/MP4 CFR recordings."""
from __future__ import annotations
import argparse, csv, json, sys
from pathlib import Path
import cv2
import mediapipe as mp

def read_timestamps(path: Path):
    rows=[]
    with path.open("r",newline="",encoding="utf-8-sig") as stream:
        reader=csv.DictReader(stream)
        required={"frame_number","timestamp_ns","cfr_ns","session_slot"}
        missing=required-set(reader.fieldnames or [])
        if missing: raise ValueError(f"{path.name}: missing columns {sorted(missing)}")
        for line,row in enumerate(reader,2):
            try:
                frame=int(row["frame_number"]); source=int(row["timestamp_ns"])
                cfr=int(row["cfr_ns"]); slot=int(row["session_slot"])
            except (TypeError,ValueError) as exc:
                raise ValueError(f"{path.name}: invalid values at line {line}") from exc
            if frame != len(rows): raise ValueError(f"{path.name}: frame_number mismatch at line {line}")
            if rows and (cfr<=rows[-1]["cfr_ns"] or slot<=rows[-1]["session_slot"] or source<rows[-1]["timestamp_ns"]):
                raise ValueError(f"{path.name}: invalid timebase order at line {line}")
            rows.append({"frame_number":frame,"timestamp_ns":source,"cfr_ns":cfr,"session_slot":slot})
    if not rows: raise ValueError(f"{path.name}: no timestamp rows")
    return rows

def process_camera(video_path:Path,timestamps_path:Path,output_path:Path,model_path:Path,
                   min_detection_confidence:float,min_presence_confidence:float,
                   min_tracking_confidence:float)->dict:
    timestamps=read_timestamps(timestamps_path)
    cap=cv2.VideoCapture(str(video_path))
    if not cap.isOpened(): raise RuntimeError(f"Cannot open video: {video_path}")
    frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps=float(cap.get(cv2.CAP_PROP_FPS))
    if frame_count!=len(timestamps):
        cap.release()
        raise ValueError(f"{video_path.name}: video frames={frame_count}, CSV rows={len(timestamps)}")
    if not model_path.is_file():
        cap.release(); raise FileNotFoundError(f"MediaPipe model not found: {model_path}")
    options=mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,num_hands=1,
        min_hand_detection_confidence=min_detection_confidence,
        min_hand_presence_confidence=min_presence_confidence,
        min_tracking_confidence=min_tracking_confidence)
    fields=["frame_number","timestamp_ms","timestamp_ns","cfr_ns","session_slot",
            "hand_index","landmark_id","x_px","y_px","z_normalized","x_normalized","y_normalized"]
    processed=detected=landmark_rows=0
    output_path.parent.mkdir(parents=True,exist_ok=True)
    landmarker=mp.tasks.vision.HandLandmarker.create_from_options(options)
    try:
        with output_path.open("w",newline="",encoding="utf-8") as output_file:
            writer=csv.DictWriter(output_file,fieldnames=fields); writer.writeheader()
            frame_no=0
            while True:
                ok,frame=cap.read()
                if not ok: break
                stamp=timestamps[frame_no]
                # MediaPipe VIDEO timestamp follows the common CFR timeline,
                # not source capture timestamps (which repeat on duplicates).
                timestamp_ms=round(stamp["cfr_ns"]/1_000_000)
                rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
                result=landmarker.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb),timestamp_ms)
                processed+=1
                if result.hand_landmarks:
                    detected+=1
                    for hand_index,hand in enumerate(result.hand_landmarks):
                        for landmark_id,lm in enumerate(hand):
                            writer.writerow({
                                "frame_number":frame_no,"timestamp_ms":timestamp_ms,
                                "timestamp_ns":stamp["timestamp_ns"],"cfr_ns":stamp["cfr_ns"],
                                "session_slot":stamp["session_slot"],"hand_index":hand_index,
                                "landmark_id":landmark_id,"x_px":round(lm.x*width,3),
                                "y_px":round(lm.y*height,3),"z_normalized":round(lm.z,6),
                                "x_normalized":round(lm.x,6),"y_normalized":round(lm.y,6)})
                            landmark_rows+=1
                frame_no+=1
                if frame_no%100==0: print(f"  {video_path.name}: {frame_no}/{frame_count}")
    finally:
        landmarker.close(); cap.release()
    if processed!=frame_count: raise RuntimeError(f"{video_path.name}: processed {processed}/{frame_count}")
    return {"video":video_path.name,"timestamps_csv":timestamps_path.name,
            "output_csv":output_path.name,"video_frames":frame_count,"processed_frames":processed,
            "detected_frames":detected,"frames_without_detection":frame_count-detected,
            "landmark_rows":landmark_rows,"width":width,"height":height,"source_fps":fps,
            "timebase":"CFR session_slot/cfr_ns"}

def main():
    parser=argparse.ArgumentParser(description="Batch MediaPipe Hand landmark extraction.")
    parser.add_argument("--input-dir",type=Path,required=True)
    parser.add_argument("--output-dir",type=Path,default=None)
    parser.add_argument("--model",type=Path,default=Path("models/hand_landmarker.task"))
    parser.add_argument("--min-detection-confidence",type=float,default=0.5)
    parser.add_argument("--min-presence-confidence",type=float,default=0.5)
    parser.add_argument("--min-tracking-confidence",type=float,default=0.5)
    args=parser.parse_args()
    input_dir=args.input_dir.expanduser().resolve(); model=args.model.expanduser().resolve()
    if not input_dir.is_dir(): raise NotADirectoryError(input_dir)
    output=(args.output_dir.expanduser().resolve() if args.output_dir else Path("data/processed")/input_dir.name)
    output.mkdir(parents=True,exist_ok=True)
    timestamp_files=sorted(input_dir.glob("*_timestamps.csv"))
    if len(timestamp_files)!=4: raise ValueError(f"Expected 4 timestamp CSVs, found {len(timestamp_files)}")
    reports={}
    for timestamps_path in timestamp_files:
        name=timestamps_path.name[:-len("_timestamps.csv")]
        video=next((p for p in (input_dir/f"{name}.avi",input_dir/f"{name}.mp4") if p.is_file()),None)
        if video is None: raise FileNotFoundError(f"Video missing for {name}")
        print(f"Processing {name}...")
        reports[name]=process_camera(video,timestamps_path,output/f"{name}_landmarks.csv",model,
            args.min_detection_confidence,args.min_presence_confidence,args.min_tracking_confidence)
    (output/"processing_report.json").write_text(json.dumps(reports,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"Batch processing completed: {output}")
    return 0

if __name__=="__main__":
    try: raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}",file=sys.stderr); raise SystemExit(1)
