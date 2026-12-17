from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import pandas as pd


CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14),
    (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)
]


def render_camera(video_path: Path, landmarks: pd.DataFrame, output_path: Path) -> dict:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Не удалось открыть видео: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0:
        fps = 60.0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height), True)
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Не удалось создать видеофайл: {output_path}")

    by_frame: dict[int, dict[int, tuple[int, int]]] = {}
    camera_name = video_path.stem.replace("_synced", "")
    camera_rows = landmarks[landmarks["camera"].astype(str) == camera_name]
    for row in camera_rows.itertuples(index=False):
        if pd.isna(row.x_px) or pd.isna(row.y_px):
            continue
        by_frame.setdefault(int(row.sync_index), {})[int(row.landmark_id)] = (
            int(round(float(row.x_px))), int(round(float(row.y_px)))
        )

    written = 0
    try:
        frame_index = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            points = by_frame.get(frame_index, {})
            for a, b in CONNECTIONS:
                if a in points and b in points:
                    pa, pb = points[a], points[b]
                    if (0 <= pa[0] < width and 0 <= pa[1] < height and
                            0 <= pb[0] < width and 0 <= pb[1] < height):
                        cv2.line(frame, pa, pb, (60, 220, 100), 2, cv2.LINE_AA)
            for x, y in points.values():
                if 0 <= x < width and 0 <= y < height:
                    cv2.circle(frame, (x, y), 4, (30, 80, 255), -1, cv2.LINE_AA)
            writer.write(frame)
            written += 1
            frame_index += 1
            if written % 200 == 0:
                print(f"  {camera_name}: {written}/{frame_count} кадров")
    finally:
        writer.release()
        cap.release()

    if written != frame_count:
        raise RuntimeError(
            f"{video_path.name}: записано {written} из {frame_count} кадров"
        )
    return {
        "camera": camera_name,
        "source_video": video_path.name,
        "output_video": output_path.name,
        "frames": written,
        "fps": fps,
        "width": width,
        "height": height,
        "codec": "MJPG"
    }


def main():
    parser = argparse.ArgumentParser(
        description="Создание видео с наложенными ориентирами кисти."
    )
    parser.add_argument("--video-dir", type=Path, required=True,
                        help="Каталог синхронизированных видео")
    parser.add_argument("--landmarks", type=Path, required=True,
                        help="CSV с объединёнными координатами суставов")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="Каталог для аннотированных видео")
    args = parser.parse_args()

    video_dir = args.video_dir.expanduser().resolve()
    landmarks_path = args.landmarks.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if not video_dir.is_dir():
        raise NotADirectoryError(video_dir)
    if not landmarks_path.is_file():
        raise FileNotFoundError(landmarks_path)

    landmarks = pd.read_csv(landmarks_path)
    required = {"camera", "sync_index", "landmark_id", "x_px", "y_px"}
    missing = required - set(landmarks.columns)
    if missing:
        raise ValueError(f"В CSV отсутствуют столбцы: {sorted(missing)}")

    reports = {}
    for number in range(1, 5):
        camera = f"cam_{number}"
        source = next(
            (video_dir / f"{camera}_synced{ext}" for ext in (".avi", ".mp4")
             if (video_dir / f"{camera}_synced{ext}").is_file()),
            None
        )
        if source is None:
            raise FileNotFoundError(f"Не найдено синхронизированное видео для {camera}")
        destination = output_dir / f"{camera}_annotated.avi"
        print(f"Создание аннотированного видео: {camera}")
        reports[camera] = render_camera(source, landmarks, destination)

    output_dir.mkdir(parents=True, exist_ok=True)
    import json
    (output_dir / "visualization_report.json").write_text(
        json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Аннотированные видео сохранены: {output_dir}")


if __name__ == "__main__":
    main()
