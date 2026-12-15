import pytest
from video_synchronizer import inspect_video
from conftest import write_dummy_video


def test_inspect_video_ok(tmp_path):
    v = tmp_path / "cam.mp4"
    write_dummy_video(v, n_frames=12, fps=25.0, width=80, height=60)
    count, fps, w, h = inspect_video(v)
    assert count == 12
    assert abs(fps - 25.0) < 1e-3
    assert (w, h) == (80, 60)


def test_inspect_video_missing(tmp_path):
    with pytest.raises(RuntimeError, match="Cannot open video"):
        inspect_video(tmp_path / "nope.mp4")


def test_inspect_video_corrupt(tmp_path):
    v = tmp_path / "corrupt.mp4"
    v.write_bytes(b"not a video")
    with pytest.raises(RuntimeError):
        inspect_video(v)