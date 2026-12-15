import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import write_dummy_video, write_timestamps_csv


def run_cli(input_dir, output_dir, extra_args=()):
    cmd = [
        sys.executable, "video_synchronizer.py",
        "--input-dir", str(input_dir),
        "--output-dir", str(output_dir),
        *extra_args,
    ]
    return subprocess.run(cmd, capture_output=True, text=True)


def test_cli_end_to_end(tmp_camera_dir, tmp_path):
    out = tmp_path / "sync_out"
    res = run_cli(tmp_camera_dir, out)
    assert res.returncode == 0, res.stderr

    # файлы созданы
    assert (out / "sync_manifest.csv").exists()
    assert (out / "sync_report.json").exists()
    assert (out / "cam_1_synced.mp4").exists()
    assert (out / "cam_2_synced.mp4").exists()

    # отчёт корректен
    report = json.loads((out / "sync_report.json").read_text(encoding="utf-8"))
    assert report["reference_camera"] == "cam_1"
    assert report["complete_synchronized_sets"] == 10
    assert report["cameras"]["cam_1"]["delta_ms_median"] == 0.0
    assert abs(report["cameras"]["cam_2"]["delta_ms_median"] - 5.0) < 1e-3

    # манифест: 10 строк
    rows = list(csv.DictReader((out / "sync_manifest.csv").open(encoding="utf-8-sig")))
    assert len(rows) == 10
    assert rows[0]["cam_1_frame_index"] == "0"
    assert rows[0]["cam_2_frame_index"] == "0"


def test_cli_no_video(tmp_camera_dir, tmp_path):
    out = tmp_path / "sync_out"
    res = run_cli(tmp_camera_dir, out, extra_args=["--no-video"])
    assert res.returncode == 0
    assert (out / "sync_manifest.csv").exists()
    assert not (out / "cam_1_synced.mp4").exists()


def test_cli_tolerance_too_small(tmp_camera_dir, tmp_path):
    """Сдвиг 5 мс, а допуск 1 мс → нет полных наборов → ошибка."""
    out = tmp_path / "sync_out"
    res = run_cli(tmp_camera_dir, out, extra_args=["--tolerance-ms", "1"])
    assert res.returncode != 0
    assert "No complete synchronized frame sets" in res.stderr


def test_cli_unknown_reference(tmp_camera_dir, tmp_path):
    out = tmp_path / "sync_out"
    res = run_cli(tmp_camera_dir, out, extra_args=["--reference", "cam_99"])
    assert res.returncode != 0
    assert "not found" in res.stderr


def test_cli_reference_is_first_alphabetically(tmp_camera_dir, tmp_path):
    out = tmp_path / "sync_out"
    res = run_cli(tmp_camera_dir, out, extra_args=["--reference", "cam_2"])
    assert res.returncode == 0
    report = json.loads((out / "sync_report.json").read_text(encoding="utf-8"))
    assert report["reference_camera"] == "cam_2"
    # cam_1 теперь имеет residual -5 мс
    assert abs(report["cameras"]["cam_1"]["delta_ms_median"] + 5.0) < 1e-3