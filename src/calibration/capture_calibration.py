"""
Сбор изображений шахматной доски для внутренней калибровки камер.

Запуск из корня проекта:
    python -m src.calibration.capture_calibration

Управление:
    1, 2, 3, 4 — переключиться на камеру с этим индексом;
    S — сохранить текущий кадр выбранной камеры (если доска найдена);
    Q или Esc — завершить работу.

Сохраняются исходные кадры без наложенной разметки:
    data/calibration/intrinsics/cam1/frame_0001.png
    ...
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2


CAMERA_INDICES = (1, 2, 3, 4)
BOARD_SIZE = (9, 6)  # количество внутренних углов: столбцы, строки
SQUARE_SIZE_MM = 24.0

FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
REQUESTED_FPS = 20
FOURCC = "MJPG"

WINDOW_NAME = "Сбор кадров для калибровки"

DETECT_EVERY_N_FRAMES = 5

PREVIEW_WIDTH = 960
PREVIEW_HEIGHT = 540


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Сбор калибровочных изображений с камер."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/calibration/intrinsics"),
        help="Каталог для сохранения изображений.",
    )
    parser.add_argument(
        "--width", type=int, default=FRAME_WIDTH,
        help="Ширина кадра камеры.",
    )
    parser.add_argument(
        "--height", type=int, default=FRAME_HEIGHT,
        help="Высота кадра камеры.",
    )
    parser.add_argument(
        "--fps", type=int, default=REQUESTED_FPS,
        help="Запрашиваемая частота кадров.",
    )
    parser.add_argument(
        "--min-interval", type=float, default=1.0,
        help="Минимальный интервал между сохранениями, секунд.",
    )
    parser.add_argument(
        "--detect-every", type=int, default=DETECT_EVERY_N_FRAMES,
        help="Детектировать доску раз в N кадров.",
    )
    parser.add_argument(
        "--debug-timing", action="store_true",
        help="Выводить замеры времени read/detect/preview.",
    )
    return parser.parse_args()


def open_camera(index: int, args: argparse.Namespace) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"Не удалось открыть камеру с индексом {index}.")

    fourcc = cv2.VideoWriter_fourcc(*FOURCC)
    cap.set(cv2.CAP_PROP_FOURCC, fourcc)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FOURCC, fourcc)

    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS)

    if (actual_width, actual_height) != (args.width, args.height):
        cap.release()
        raise RuntimeError(
            f"Камера {index}: запрошено {args.width}x{args.height}, "
            f"получено {actual_width}x{actual_height}."
        )

    print(
        f"Камера {index}: {actual_width}x{actual_height}, "
        f"{actual_fps:.1f} FPS"
    )
    return cap


def detect_board_fast(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    found, corners = cv2.findChessboardCornersSB(
        gray,
        BOARD_SIZE,
        flags=cv2.CALIB_CB_NORMALIZE_IMAGE,
    )

    if found and corners is not None:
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


def detect_board_accurate(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    found, corners = cv2.findChessboardCornersSB(
        gray,
        BOARD_SIZE,
        flags=cv2.CALIB_CB_NORMALIZE_IMAGE
        | cv2.CALIB_CB_EXHAUSTIVE
        | cv2.CALIB_CB_ACCURACY,
    )

    if found and corners is not None:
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


def make_preview(frame, found: bool, corners, camera_index: int,
                 saved_count: int):
    preview = frame.copy()

    if found and corners is not None:
        cv2.drawChessboardCorners(preview, BOARD_SIZE, corners, found)

    status = "ДОСКА НАЙДЕНА" if found else "ДОСКА НЕ НАЙДЕНА"
    color = (0, 210, 0) if found else (0, 0, 255)

    cv2.putText(
        preview, f"CAM {camera_index} | {status}",
        (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2,
        cv2.LINE_AA,
    )
    cv2.putText(
        preview, f"Saved: {saved_count}",
        (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2,
        cv2.LINE_AA,
    )
    return preview


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    caps: dict[int, cv2.VideoCapture] = {}
    saved_counts = {index: 0 for index in CAMERA_INDICES}
    last_saved_at = {index: 0.0 for index in CAMERA_INDICES}

    # Текущая активная камера.
    active_camera = CAMERA_INDICES[0]

    latest_frame = None
    latest_detection = (False, None)
    frame_counter = 0

    timing = {
        "read": 0.0,
        "detect": 0.0,
        "preview": 0.0,
        "total": 0.0,
        "cycles": 0,
    }
    last_timing_print = time.perf_counter()

    print("Открытие камер...")
    try:
        for index in CAMERA_INDICES:
            caps[index] = open_camera(index, args)

        print("\nКамеры готовы.")
        print(f"Доска: {BOARD_SIZE[0]}x{BOARD_SIZE[1]} внутренних углов.")
        print(f"Размер клетки: {SQUARE_SIZE_MM:.1f} мм.")
        print(f"Каталог: {args.output.resolve()}")
        print(
            f"Детектирование: раз в {args.detect_every} кадров "
            f"(быстрый детектор), по S — точный детектор."
        )
        print("\nУправление:")
        print("  1, 2, 3, 4 — переключиться на камеру.")
        print("  S — сохранить кадр активной камеры.")
        print("  Q или Esc — выход.")
        print(f"\nАктивная камера: {active_camera}\n")

        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

        while True:
            cycle_start = time.perf_counter()

            t0 = time.perf_counter()
            ok, frame = caps[active_camera].read()
            t1 = time.perf_counter()

            if ok and frame is not None:
                latest_frame = frame
                frame_counter += 1

                should_detect = (
                    frame_counter % args.detect_every == 0
                    or frame_counter == 1
                )

                if should_detect:
                    found, corners = detect_board_fast(frame)
                    latest_detection = (found, corners)
                else:
                    found, corners = latest_detection

                t2 = time.perf_counter()

                preview = make_preview(
                    frame, found, corners,
                    active_camera, saved_counts[active_camera],
                )
                preview = cv2.resize(
                    preview, (PREVIEW_WIDTH, PREVIEW_HEIGHT),
                    interpolation=cv2.INTER_AREA,
                )
                cv2.imshow(WINDOW_NAME, preview)
                t3 = time.perf_counter()

                timing["read"] += t1 - t0
                timing["detect"] += t2 - t1
                timing["preview"] += t3 - t2
            else:
                latest_frame = None
                latest_detection = (False, None)

            key = cv2.waitKey(1) & 0xFF

            timing["total"] += time.perf_counter() - cycle_start
            timing["cycles"] += 1

            now = time.perf_counter()
            if now - last_timing_print >= 1.0 and timing["cycles"] > 0:
                cycles = timing["cycles"]
                if args.debug_timing:
                    print(
                        f"[timing] цикл={1000*timing['total']/cycles:.1f}ms "
                        f"read={1000*timing['read']/cycles:.1f}ms "
                        f"detect={1000*timing['detect']/cycles:.1f}ms "
                        f"preview={1000*timing['preview']/cycles:.1f}ms"
                    )
                timing = {
                    "read": 0.0,
                    "detect": 0.0,
                    "preview": 0.0,
                    "total": 0.0,
                    "cycles": 0,
                }
                last_timing_print = now

            if key in (ord("q"), ord("Q"), 27):
                break

            # Переключение активной камеры.
            if key in (ord("1"), ord("2"), ord("3"), ord("4")):
                new_camera = int(chr(key))
                if new_camera in CAMERA_INDICES:
                    active_camera = new_camera
                    latest_frame = None
                    latest_detection = (False, None)
                    frame_counter = 0
                    print(
                        f"\nАктивная камера: {active_camera} "
                        f"(сохранено: {saved_counts[active_camera]})"
                    )

            if key in (ord("s"), ord("S")):
                if latest_frame is None:
                    print("Нет кадра для сохранения.")
                    continue

                found, corners = detect_board_accurate(latest_frame)
                latest_detection = (found, corners)

                if not found:
                    print(
                        f"Камера {active_camera}: пропуск — шахматная "
                        "доска не обнаружена."
                    )
                    continue

                now_mono = time.monotonic()
                if now_mono - last_saved_at[active_camera] < args.min_interval:
                    print(
                        f"Камера {active_camera}: пропуск — подожди "
                        f"{args.min_interval:.1f} с между сохранениями."
                    )
                    continue

                camera_dir = args.output / f"cam{active_camera}"
                camera_dir.mkdir(parents=True, exist_ok=True)
                next_number = saved_counts[active_camera] + 1
                filename = camera_dir / f"frame_{next_number:04d}.png"

                if cv2.imwrite(str(filename), latest_frame):
                    saved_counts[active_camera] = next_number
                    last_saved_at[active_camera] = now_mono
                    print(
                        f"Камера {active_camera}: сохранён {filename} "
                        f"(всего: {saved_counts[active_camera]})"
                    )
                else:
                    print(f"ОШИБКА записи файла: {filename}")

    except KeyboardInterrupt:
        print("\nОстановка по Ctrl+C.")
    finally:
        for cap in caps.values():
            cap.release()
        cv2.destroyAllWindows()

    print("\nСбор завершён. Итоговое количество кадров:")
    for index in CAMERA_INDICES:
        print(f"  cam{index}: {saved_counts[index]}")


if __name__ == "__main__":
    main()