import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))


def write_timestamps_csv(path: Path, timestamps_ns: list[int], frame_numbers=None):
    """Пишет CSV в формате frame_number,timestamp_ns."""
    if frame_numbers is None:
        frame_numbers = list(range(len(timestamps_ns)))
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["frame_number", "timestamp_ns"])
        for fn, ts in zip(frame_numbers, timestamps_ns):
            w.writerow([fn, ts])


def write_dummy_video(path: Path, n_frames: int, fps: float = 30.0,
                      width: int = 64, height: int = 48, color=(0, 0, 255)):
    """Создаёт валидный MP4 с n_frames кадрами."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    assert writer.isOpened(), f"cannot open writer for {path}"
    for i in range(n_frames):
        frame = np.full((height, width, 3), color, dtype=np.uint8)
        # нарисуем номер кадра, чтобы визуально отличать
        cv2.putText(frame, str(i), (5, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        writer.write(frame)
    writer.release()


@pytest.fixture
def tmp_camera_dir(tmp_path: Path):
    """
    Создаёт временную папку с двумя камерами:
      cam_1: 10 кадров, timestamp = 1_000_000_000 + i*33_333_333
      cam_2: 10 кадров, timestamp = 1_000_000_000 + i*33_333_333 + 5_000_000 (сдвиг 5 мс)
    """
    n = 10
    step = 33_333_333  # ~30 fps

    ts1 = [1_000_000_000 + i * step for i in range(n)]
    ts2 = [1_000_000_000 + i * step + 5_000_000 for i in range(n)]

    write_dummy_video(tmp_path / "cam_1.mp4", n, fps=30.0)
    write_dummy_video(tmp_path / "cam_2.mp4", n, fps=30.0, color=(0, 255, 0))
    write_timestamps_csv(tmp_path / "cam_1_timestamps.csv", ts1)
    write_timestamps_csv(tmp_path / "cam_2_timestamps.csv", ts2)

    return tmp_path