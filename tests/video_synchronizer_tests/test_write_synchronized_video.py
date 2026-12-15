import cv2
import pytest
from video_synchronizer import CameraData, write_synchronized_video
from conftest import write_dummy_video


def make_cam_from_dir(tmp_path, name="cam_1", n=10):
    v = tmp_path / f"{name}.mp4"
    write_dummy_video(v, n, fps=30.0)
    return CameraData(
        name=name,
        video_path=v,
        csv_path=None,
        timestamps_ns=[i * 33_333_333 for i in range(n)],
        frame_count=n,
        fps=30.0,
        width=64,
        height=48,
    )


def test_write_synchronized_video_subset(tmp_path):
    cam = make_cam_from_dir(tmp_path, n=10)
    out = tmp_path / "out.mp4"
    written = write_synchronized_video(cam, [0, 2, 4, 6, 8], out, output_fps=30.0)
    assert written == 5
    assert out.exists() and out.stat().st_size > 0

    # проверим, что реально 5 кадров
    cap = cv2.VideoCapture(str(out))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 5
    cap.release()


def test_write_synchronized_video_wrong_count(tmp_path, monkeypatch):
    """Если видео 'повреждено' и кадров меньше — должно упасть."""
    cam = make_cam_from_dir(tmp_path, n=5)
    out = tmp_path / "out.mp4"
    # просим 5 кадров, но симулируем, что прочиталось меньше
    # (простой способ — запросить индексы, которых нет)
    with pytest.raises(RuntimeError, match="wrote .* frames, expected"):
        write_synchronized_video(cam, [0, 1, 2, 3, 4, 99], out, output_fps=30.0)