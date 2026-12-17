"""
Внутренняя калибровка камер по собранным изображениям шахматной доски.

Запуск из корня проекта:
    python -m src.calibration.calibrate_intrinsics

Читает:
    data/calibration/intrinsics/cam1/frame_*.png
    ...
Пишет:
    data/calibration/intrinsics/cam1_intrinsics.json
    data/calibration/intrinsics/cam1_intrinsics.yml
    data/calibration/intrinsics/calibration_summary.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


CAMERA_INDICES = (1, 2, 3, 4)
BOARD_SIZE = (9, 6)          # внутренние углы: столбцы, строки
SQUARE_SIZE_MM = 24.0
MIN_IMAGES = 10              # минимум для устойчивой калибровки

# Порог ошибки репроекции для автоматического исключения кадра.
MAX_FRAME_ERROR = 1.0
MAX_OUTLIER_ITERATIONS = 5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Внутренняя калибровка камер по шахматной доске."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/calibration/intrinsics"),
        help="Каталог с cam{N}/frame_*.png.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Каталог для результатов (по умолчанию = --input).",
    )
    parser.add_argument(
        "--square-size",
        type=float,
        default=SQUARE_SIZE_MM,
        help="Размер клетки в мм.",
    )
    parser.add_argument(
        "--min-images",
        type=int,
        default=MIN_IMAGES,
        help="Минимальное число изображений для калибровки.",
    )
    parser.add_argument(
        "--max-frame-error",
        type=float,
        default=MAX_FRAME_ERROR,
        help="Порог ошибки репроекции для исключения кадра.",
    )
    parser.add_argument(
        "--no-outlier-filter",
        action="store_true",
        help="Отключить автоматическое исключение плохих кадров.",
    )
    return parser.parse_args()


def build_object_points() -> np.ndarray:
    """3D-координаты внутренних углов доски в плоскости Z=0."""
    cols, rows = BOARD_SIZE
    objp = np.zeros((cols * rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    return objp


def detect_corners(gray: np.ndarray):
    """Возвращает (found, corners) для одного изображения."""
    found, corners = cv2.findChessboardCornersSB(
        gray,
        BOARD_SIZE,
        flags=cv2.CALIB_CB_NORMALIZE_IMAGE
        | cv2.CALIB_CB_EXHAUSTIVE
        | cv2.CALIB_CB_ACCURACY,
    )
    if found and corners is not None and len(corners) == BOARD_SIZE[0] * BOARD_SIZE[1]:
        return True, corners

    found, corners = cv2.findChessboardCorners(
        gray,
        BOARD_SIZE,
        flags=cv2.CALIB_CB_ADAPTIVE_THRESH
        | cv2.CALIB_CB_NORMALIZE_IMAGE,
    )
    if found and corners is not None:
        criteria = (
            cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
            30,
            0.001,
        )
        corners = cv2.cornerSubPix(
            gray, corners, (11, 11), (-1, -1), criteria
        )
        return True, corners

    return False, None


def compute_frame_errors(
    object_points,
    image_points,
    rvecs,
    tvecs,
    camera_matrix,
    dist_coeffs,
) -> list[float]:
    """Среднеквадратичная ошибка репроекции для каждого кадра."""
    errors = []

    for i in range(len(object_points)):
        projected, _ = cv2.projectPoints(
            object_points[i],
            rvecs[i],
            tvecs[i],
            camera_matrix,
            dist_coeffs,
        )

        observed = np.asarray(
            image_points[i], dtype=np.float64
        ).reshape(-1, 2)
        projected = np.asarray(
            projected, dtype=np.float64
        ).reshape(-1, 2)

        error = (
            np.linalg.norm(observed - projected)
            / np.sqrt(len(projected))
        )
        errors.append(float(error))

    return errors


def calibrate_camera(
    image_paths: list[Path],
    square_size: float,
    min_images: int,
    max_frame_error: float,
    outlier_filter: bool,
) -> dict | None:
    """Калибрует одну камеру. Возвращает словарь или None."""

    objp_template = build_object_points()
    objp_template[:, :2] *= square_size

    object_points = []
    image_points = []
    used_files = []
    image_size = None

    for path in image_paths:
        frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if frame is None:
            print(f"  Не удалось прочитать {path}")
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found, corners = detect_corners(gray)

        if not found:
            print(f"  Пропуск (доска не найдена): {path.name}")
            continue

        if image_size is None:
            image_size = (gray.shape[1], gray.shape[0])
        elif image_size != (gray.shape[1], gray.shape[0]):
            print(f"  Пропуск (другой размер): {path.name}")
            continue

        object_points.append(objp_template.copy())
        image_points.append(corners)
        used_files.append(path.name)

    if len(used_files) < min_images:
        print(
            f"  Недостаточно изображений: {len(used_files)} "
            f"(нужно минимум {min_images})."
        )
        return None

    print(f"  Использовано изображений: {len(used_files)}")

    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        100,
        1e-6,
    )

    rms, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        object_points,
        image_points,
        image_size,
        None,
        None,
        flags=0,
        criteria=criteria,
    )

    frame_errors = compute_frame_errors(
        object_points,
        image_points,
        rvecs,
        tvecs,
        camera_matrix,
        dist_coeffs,
    )

    print(
        f"  Первичная калибровка: RMS={rms:.4f}, "
        f"макс. ошибка кадра={max(frame_errors):.4f}"
    )

    # Автоматическое исключение плохих кадров.
    if outlier_filter:
        for iteration in range(MAX_OUTLIER_ITERATIONS):
            bad_indices = [
                i for i, e in enumerate(frame_errors)
                if e > max_frame_error
            ]

            if not bad_indices:
                break

            keep_indices = [
                i for i in range(len(frame_errors))
                if i not in bad_indices
            ]

            if len(keep_indices) < min_images:
                print(
                    f"  Итерация {iteration}: осталось бы "
                    f"{len(keep_indices)} кадров, меньше минимума "
                    f"{min_images}. Прекращаем исключение."
                )
                break

            removed = [
                used_files[i] for i in bad_indices
            ]

            print(
                f"  Итерация {iteration}: исключено "
                f"{len(bad_indices)} кадров: "
                + ", ".join(removed)
            )

            object_points = [
                object_points[i] for i in keep_indices
            ]
            image_points = [
                image_points[i] for i in keep_indices
            ]
            used_files = [
                used_files[i] for i in keep_indices
            ]

            rms, camera_matrix, dist_coeffs, rvecs, tvecs = (
                cv2.calibrateCamera(
                    object_points,
                    image_points,
                    image_size,
                    None,
                    None,
                    flags=0,
                    criteria=criteria,
                )
            )

            frame_errors = compute_frame_errors(
                object_points,
                image_points,
                rvecs,
                tvecs,
                camera_matrix,
                dist_coeffs,
            )

            print(
                f"  Перекалибровка: RMS={rms:.4f}, "
                f"макс. ошибка кадра={max(frame_errors):.4f}"
            )

    # Вывод ошибок по кадрам.
    print("  Ошибки по кадрам:")
    sorted_errors = sorted(
        zip(frame_errors, used_files),
        reverse=True,
    )
    for error, name in sorted_errors:
        marker = (
            " <-- ВЫБРОСИТЬ"
            if error > max_frame_error
            else ""
        )
        print(f"    {name}: {error:.3f}{marker}")

    mean_reprojection_error = (
        float(np.mean(frame_errors))
        if frame_errors
        else 0.0
    )

    return {
        "image_size": list(image_size),
        "camera_matrix": camera_matrix.tolist(),
        "dist_coeffs": dist_coeffs.tolist(),
        "rms_reprojection_error": float(rms),
        "mean_reprojection_error": mean_reprojection_error,
        "max_frame_error": float(max(frame_errors)),
        "num_images": len(used_files),
        "used_files": used_files,
        "frame_errors": {
            name: error
            for error, name in sorted_errors
        },
        "board_size": list(BOARD_SIZE),
        "square_size_mm": float(square_size),
    }


def save_result(
    camera_index: int,
    result: dict,
    output_dir: Path,
) -> None:
    """Сохраняет результат в JSON и YAML (OpenCV-формат)."""

    json_path = output_dir / f"cam{camera_index}_intrinsics.json"
    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=4)

    yaml_path = output_dir / f"cam{camera_index}_intrinsics.yml"
    fs = cv2.FileStorage(str(yaml_path), cv2.FILE_STORAGE_WRITE)
    fs.write("image_width", int(result["image_size"][0]))
    fs.write("image_height", int(result["image_size"][1]))
    fs.write("camera_matrix", np.array(result["camera_matrix"]))
    fs.write("dist_coeffs", np.array(result["dist_coeffs"]))
    fs.write("rms_reprojection_error", result["rms_reprojection_error"])
    fs.write(
        "mean_reprojection_error",
        result["mean_reprojection_error"],
    )
    fs.write("num_images", int(result["num_images"]))
    fs.release()

    print(f"  Сохранено: {json_path.name}, {yaml_path.name}")


def main() -> None:
    args = parse_args()
    output_dir = args.output or args.input
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "board_size": list(BOARD_SIZE),
        "square_size_mm": float(args.square_size),
        "max_frame_error": float(args.max_frame_error),
        "cameras": {},
    }

    for index in CAMERA_INDICES:
        camera_dir = args.input / f"cam{index}"

        if not camera_dir.exists():
            print(f"\nКамера {index}: каталог {camera_dir} не найден.")
            continue

        image_paths = sorted(camera_dir.glob("frame_*.png"))

        if not image_paths:
            print(f"\nКамера {index}: нет изображений.")
            continue

        print(f"\nКамера {index}: найдено {len(image_paths)} изображений.")

        result = calibrate_camera(
            image_paths,
            square_size=args.square_size,
            min_images=args.min_images,
            max_frame_error=args.max_frame_error,
            outlier_filter=not args.no_outlier_filter,
        )

        if result is None:
            summary["cameras"][f"cam{index}"] = {
                "status": "failed",
            }
            continue

        save_result(index, result, output_dir)

        summary["cameras"][f"cam{index}"] = {
            "status": "ok",
            "image_size": result["image_size"],
            "rms_reprojection_error": result["rms_reprojection_error"],
            "mean_reprojection_error": result["mean_reprojection_error"],
            "max_frame_error": result["max_frame_error"],
            "num_images": result["num_images"],
            "fx": result["camera_matrix"][0][0],
            "fy": result["camera_matrix"][1][1],
            "cx": result["camera_matrix"][0][2],
            "cy": result["camera_matrix"][1][2],
        }

    summary_path = output_dir / "calibration_summary.json"
    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=4)

    print(f"\nСводка сохранена: {summary_path}")
    print("\nИтог:")
    for camera_id, info in summary["cameras"].items():
        if info.get("status") == "ok":
            print(
                f"  {camera_id}: OK, RMS={info['rms_reprojection_error']:.4f}, "
                f"mean={info['mean_reprojection_error']:.4f}, "
                f"max={info['max_frame_error']:.4f}, "
                f"images={info['num_images']}"
            )
        else:
            print(f"  {camera_id}: FAILED")


if __name__ == "__main__":
    main()