import pytest
from video_synchronizer import read_timestamps
from conftest import write_timestamps_csv


def test_read_timestamps_basic(tmp_path):
    p = tmp_path / "cam_timestamps.csv"
    write_timestamps_csv(p, [100, 200, 300])
    assert read_timestamps(p) == [100, 200, 300]


def test_read_timestamps_ignores_frame_number(tmp_path):
    p = tmp_path / "cam_timestamps.csv"
    # frame_number = -1 (как у live-потоков)
    write_timestamps_csv(p, [10, 20, 30], frame_numbers=[-1, -1, -1])
    assert read_timestamps(p) == [10, 20, 30]


def test_read_timestamps_missing_column(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("frame_number,other\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must contain a 'timestamp_ns' column"):
        read_timestamps(p)


def test_read_timestamps_invalid_value(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("frame_number,timestamp_ns\n1,not_a_number\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid timestamp_ns"):
        read_timestamps(p)


def test_read_timestamps_not_increasing(tmp_path):
    p = tmp_path / "bad.csv"
    write_timestamps_csv(p, [100, 100, 200])  # дубликат
    with pytest.raises(ValueError, match="strictly increasing"):
        read_timestamps(p)


def test_read_timestamps_empty(tmp_path):
    p = tmp_path / "empty.csv"
    p.write_text("frame_number,timestamp_ns\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no timestamp rows"):
        read_timestamps(p)