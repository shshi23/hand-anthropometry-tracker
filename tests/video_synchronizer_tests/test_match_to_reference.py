import pytest
from video_synchronizer import match_to_reference


def test_match_perfect_alignment():
    ref = [0, 100, 200, 300]
    cam = [0, 100, 200, 300]
    assert match_to_reference(ref, cam, tolerance_ns=10) == [0, 1, 2, 3]


def test_match_within_tolerance():
    ref = [0, 100, 200]
    cam = [5, 105, 205]  # сдвиг 5
    assert match_to_reference(ref, cam, tolerance_ns=10) == [0, 1, 2]


def test_match_outside_tolerance():
    ref = [0, 100, 200]
    cam = [50, 150, 250]  # сдвиг 50 > 10
    assert match_to_reference(ref, cam, tolerance_ns=10) == [None, None, None]


def test_match_one_to_one_consumption():
    """Каждый кадр камеры используется не более одного раза."""
    ref = [0, 100, 200]
    cam = [0, 50, 100, 200]  # лишний кадр 50
    matches = match_to_reference(ref, cam, tolerance_ns=10)
    assert matches == [0, 2, 3]
    # индекс 1 (кадр 50) пропущен — не использован дважды
    assert len(set(m for m in matches if m is not None)) == len([m for m in matches if m is not None])


def test_match_camera_missing_frames():
    ref = [0, 100, 200, 300]
    cam = [0, 200]  # нет кадров под 100 и 300
    matches = match_to_reference(ref, cam, tolerance_ns=10)
    assert matches == [0, None, 1, None]


def test_match_camera_starts_later():
    ref = [0, 100, 200, 300]
    cam = [200, 300]
    matches = match_to_reference(ref, cam, tolerance_ns=10)
    assert matches == [None, None, 0, 1]


def test_match_camera_ends_earlier():
    ref = [0, 100, 200, 300]
    cam = [0, 100]
    matches = match_to_reference(ref, cam, tolerance_ns=10)
    assert matches == [0, 1, None, None]


def test_match_empty_camera():
    assert match_to_reference([0, 100], [], tolerance_ns=10) == [None, None]


def test_match_empty_reference():
    assert match_to_reference([], [0, 100], tolerance_ns=10) == []


def test_match_high_fps_camera():
    """Камера с более высокой частотой: выбирается ближайший кадр."""
    ref = [0, 100, 200]
    cam = [0, 30, 60, 90, 120, 150, 180, 210]  # шаг 30
    matches = match_to_reference(ref, cam, tolerance_ns=10)
    # 0 -> 0 (delta 0); 100 -> 90 (delta 10) или 120 (delta 20) -> 90; 200 -> 210 (delta 10)
    assert matches == [0, 3, 7]


def test_match_tolerance_boundary_inclusive():
    ref = [0, 100]
    cam = [10, 110]  # delta ровно 10
    assert match_to_reference(ref, cam, tolerance_ns=10) == [0, 1]


def test_match_tolerance_boundary_exclusive():
    ref = [0, 100]
    cam = [11, 111]  # delta 11 > 10
    assert match_to_reference(ref, cam, tolerance_ns=10) == [None, None]