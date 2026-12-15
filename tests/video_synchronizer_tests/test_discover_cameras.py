import pytest
from video_synchronizer import discover_cameras
from conftest import write_dummy_video, write_timestamps_csv


def test_discover_cameras_ok(tmp_camera_dir):
    cams = discover_cameras(tmp_camera_dir)
    names = [c.name for c in cams]
    assert names == ["cam_1", "cam_2"]  # отсортировано
    for c in cams:
        assert c.frame_count == 10
        assert len(c.timestamps_ns) == 10
        assert c.width == 64 and c.height == 48


def test_discover_cameras_no_csv(tmp_path):
    with pytest.raises(FileNotFoundError, match="No '\\*_timestamps.csv'"):
        discover_cameras(tmp_path)


def test_discover_cameras_missing_video(tmp_path):
    write_timestamps_csv(tmp_path / "cam_1_timestamps.csv", [1, 2, 3])
    with pytest.raises(FileNotFoundError, match="matching video"):
        discover_cameras(tmp_path)


def test_discover_cameras_count_mismatch(tmp_path):
    write_dummy_video(tmp_path / "cam_1.mp4", 5)
    write_dummy_video(tmp_path / "cam_2.mp4", 5)
    write_timestamps_csv(tmp_path / "cam_1_timestamps.csv", [1, 2, 3, 4, 5])
    write_timestamps_csv(tmp_path / "cam_2_timestamps.csv", [1, 2, 3])  # 3 != 5
    with pytest.raises(ValueError, match="does not match video frame count"):
        discover_cameras(tmp_path)


def test_discover_cameras_needs_two(tmp_path):
    write_dummy_video(tmp_path / "cam_1.mp4", 3)
    write_timestamps_csv(tmp_path / "cam_1_timestamps.csv", [1, 2, 3])
    with pytest.raises(ValueError, match="At least two camera"):
        discover_cameras(tmp_path)