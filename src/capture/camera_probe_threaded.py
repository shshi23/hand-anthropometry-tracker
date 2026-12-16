"""
camera_probe_threaded.py

Одновременный замер реального FPS нескольких USB-камер.

Запуск:
    python camera_probe_threaded.py --width 1280 --height 720 --fps 60 --fourcc MJPG --duration 10
"""

import argparse
import threading
import time

import cv2


def fourcc_to_text(value: int) -> str:
    return "".join(
        chr((value >> (8 * i)) & 0xFF)
        for i in range(4)
    )


def open_camera(index: int, width: int, height: int, fps: int, fourcc: str):
    """Открывает камеру и настраивает режим. Возвращает cap или None."""

    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)

    if not cap.isOpened():
        cap.release()
        return None

    fourcc_value = cv2.VideoWriter_fourcc(*fourcc)

    # Порядок важен: сначала FOURCC, потом разрешение/FPS,
    # потом повторно FOURCC, чтобы драйвер не откатил на YUY2.
    cap.set(cv2.CAP_PROP_FOURCC, fourcc_value)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_FOURCC, fourcc_value)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    return cap


def read_camera(
    index: int,
    cap: cv2.VideoCapture,
    duration: float,
    start_event: threading.Event,
    results: dict,
):
    """
    Читает кадры в своём потоке. Считает:
    - общее число кадров;
    - ошибки grab/retrieve;
    - таймстемпы каждого кадра (нс) для расчёта FPS по окнам.
    """

    start_event.wait()

    timestamps = []
    errors = 0

    start_ns = time.perf_counter_ns()
    deadline_ns = start_ns + int(duration * 1_000_000_000)

    while True:
        now_ns = time.perf_counter_ns()
        if now_ns >= deadline_ns:
            break

        grabbed = cap.grab()
        ts_ns = time.perf_counter_ns()

        if not grabbed:
            errors += 1
            time.sleep(0.001)
            continue

        success, frame = cap.retrieve()

        if not success or frame is None:
            errors += 1
            continue

        timestamps.append(ts_ns)

    elapsed_ns = time.perf_counter_ns() - start_ns

    results[index] = {
        "timestamps_ns": timestamps,
        "errors": errors,
        "elapsed_ns": elapsed_ns,
    }


def compute_fps_stats(timestamps_ns: list[int], elapsed_ns: int):
    """Считает средний FPS и FPS по секундным окнам."""

    if not timestamps_ns:
        return {
            "frames": 0,
            "avg_fps": 0.0,
            "min_window_fps": 0.0,
            "max_window_fps": 0.0,
            "windows": [],
        }

    frames = len(timestamps_ns)
    avg_fps = frames / (elapsed_ns / 1_000_000_000)

    # Разбиваем на окна по 1 секунде от первого кадра.
    first_ns = timestamps_ns[0]
    windows = {}
    for ts in timestamps_ns:
        bucket = (ts - first_ns) // 1_000_000_000
        windows[bucket] = windows.get(bucket, 0) + 1

    window_fps = [windows[k] for k in sorted(windows)]

    return {
        "frames": frames,
        "avg_fps": avg_fps,
        "min_window_fps": min(window_fps) if window_fps else 0,
        "max_window_fps": max(window_fps) if window_fps else 0,
        "windows": window_fps,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Одновременный замер FPS USB-камер"
    )
    parser.add_argument("--max-index", type=int, default=9)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--fourcc", type=str, default="MJPG")
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument(
        "--indices",
        type=str,
        default="",
        help="Явный список индексов через запятую, например: 1,2,3,4",
    )

    args = parser.parse_args()

    if len(args.fourcc) != 4:
        parser.error("--fourcc должен содержать 4 символа")
    if args.duration <= 0:
        parser.error("--duration должен быть больше 0")

    if args.indices.strip():
        indices = [
            int(x.strip())
            for x in args.indices.split(",")
            if x.strip()
        ]
    else:
        indices = list(range(1, args.max_index + 1))

    print("Поиск камер...")
    print(f"Индексы: {indices}")

    cameras = []

    for index in indices:
        cap = open_camera(
            index,
            args.width,
            args.height,
            args.fps,
            args.fourcc,
        )

        if cap is None:
            print(f"Камера {index}: не открылась")
            continue

        cameras.append((index, cap))
        print(f"Камера {index}: открыта")

    if not cameras:
        print("Камеры не обнаружены.")
        return

    time.sleep(1.0)  # даём драйверу применить настройки

    print("\nФактические параметры:")
    for index, cap in cameras:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        f = cap.get(cv2.CAP_PROP_FPS)
        fc = fourcc_to_text(int(cap.get(cv2.CAP_PROP_FOURCC)))
        print(f"  Камера {index}: {w}x{h}, {f:.1f} FPS, FOURCC={fc}")

    print(f"\nОдновременное чтение {args.duration:.1f} с...")

    results = {}
    threads = []
    start_event = threading.Event()

    for index, cap in cameras:
        t = threading.Thread(
            target=read_camera,
            args=(index, cap, args.duration, start_event, results),
            name=f"Camera-{index}",
            daemon=True,
        )
        threads.append(t)
        t.start()

    # Все потоки стартуют одновременно.
    start_event.set()

    for t in threads:
        t.join()

    for _, cap in cameras:
        cap.release()

    print("\nРЕЗУЛЬТАТЫ")
    print("=" * 72)

    for index, _ in cameras:
        r = results.get(index)
        if r is None:
            print(f"Камера {index}: нет результата")
            continue

        stats = compute_fps_stats(r["timestamps_ns"], r["elapsed_ns"])

        print(
            f"Камера {index}: "
            f"кадров={stats['frames']}, "
            f"ошибок={r['errors']}, "
            f"средний FPS={stats['avg_fps']:.2f}, "
            f"min/сек={stats['min_window_fps']}, "
            f"max/сек={stats['max_window_fps']}"
        )
        print(f"  по секундам: {stats['windows']}")

    print("=" * 72)
    print("Готово.")


if __name__ == "__main__":
    main()