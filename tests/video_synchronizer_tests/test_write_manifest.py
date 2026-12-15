import csv
import pytest
from video_synchronizer import CameraData, write_manifest


def make_cam(name, ts):
    return CameraData(
        name=name,
        video_path=None,
        csv_path=None,
        timestamps_ns=ts,
        frame_count=len(ts),
        fps=30.0,
        width=64,
        height=48,
    )

def test_write_manifest_columns_and_values(tmp_path):
    ref = make_cam("cam_1", [0, 100_000_000, 200_000_000])
    cam2 = make_cam("cam_2", [5_000_000, 105_000_000, 205_000_000])
    cameras = [ref, cam2]
    matches = {
        "cam_1": [0, 1, 2],
        "cam_2": [0, 1, 2],
    }
    complete = [0, 1, 2]
    out = tmp_path / "sync_manifest.csv"

    write_manifest(out, ref, cameras, matches, complete)

    rows = list(csv.DictReader(out.open(encoding="utf-8-sig")))
    assert len(rows) == 3

    expected_fields = {
        "sync_index", "reference_camera", "reference_frame_index",
        "reference_timestamp_ns",
        "cam_1_frame_index", "cam_1_timestamp_ns", "cam_1_delta_ms",
        "cam_2_frame_index", "cam_2_timestamp_ns", "cam_2_delta_ms",
    }
    assert set(rows[0].keys()) == expected_fields

    r = rows[0]
    assert r["sync_index"] == "0"
    assert r["reference_camera"] == "cam_1"
    assert r["cam_1_delta_ms"] == "0.0" 
    assert float(r["cam_2_delta_ms"]) == pytest.approx(5.0, abs=1e-3)