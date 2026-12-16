
import argparse
import threading
import time

import cv2


def fourcc_to_text(value):
    """Преобразует числовой FOURCC в строку."""
    value = int(value)
    return "".join(
        chr((value >> (8 * i)) & 0xFF)
        for i in range(4)
    )


def read_camera(index, cap, duration, results, start_event):
    """
    Читает кадры отдельной камеры в собственном потоке.
    Все потоки начинают измерение одновременно.
    """
    frame_count = 0
    error_count = 0

    start_event.wait()

    start_time = time.perf_counter()
    deadline = start_time + duration

    while time.perf_counter() < deadline:
        ret, frame = cap.read()

        if ret and frame is not None:
            frame_count += 1
        else:
            error_count += 1

    elapsed = time.perf_counter() - start_time

    results[index] = {
        "frames": frame_count,
        "errors": error_count,
        "elapsed": elapsed,
        "fps": frame_count / elapsed if elapsed > 0 else 0,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Диагностика USB-камер"
    )

    parser.add_argument("--max-index", type=int, default=9)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--fourcc", type=str, default="MJPG")
    parser.add_argument("--duration", type=float, default=10.0)

    args = parser.parse_args()

    if len(args.fourcc) != 4:
        parser.error("--fourcc должен содержать 4 символа")

    if args.duration <= 0:
        parser.error("--duration должен быть больше 0")

    cameras = []

    print("Поиск USB-камер...")
    print("Индекс 0 исключен (встроенная веб-камера).")

    # Индекс 0 пропускаем.
    for index in range(1, args.max_index + 1):
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)

        if cap.isOpened():
            cameras.append((index, cap))
            print(f"Найдена камера: индекс {index}")
        else:
            cap.release()

    if not cameras:
        print("USB-камеры не обнаружены.")
        return

    requested_fourcc = cv2.VideoWriter_fourcc(*args.fourcc)

    print("\nЗапрашиваемый режим:")
    print(f"Разрешение: {args.width}x{args.height}")
    print(f"FPS: {args.fps}")
    print(f"FOURCC: {args.fourcc}")

    print("\nНастройка камер...")
    for index, cap in cameras:
        # 1. Сначала принудительно устанавливаем MJPG
        cap.set(cv2.CAP_PROP_FOURCC, requested_fourcc)
        # 2. Затем устанавливаем разрешение и FPS
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        cap.set(cv2.CAP_PROP_FPS, args.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FOURCC, requested_fourcc)  # повторно подтверждаем

    # Даём драйверу применить настройки.
    time.sleep(1)

    print("\nФактические параметры:")

    for index, cap in cameras:
        width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        fps = cap.get(cv2.CAP_PROP_FPS)
        actual_fourcc = fourcc_to_text(
            cap.get(cv2.CAP_PROP_FOURCC)
        )

        print(
            f"Камера {index}: "
            f"{width:.0f}x{height:.0f}, "
            f"{fps:.1f} FPS, "
            f"FOURCC={actual_fourcc}"
        )

    print("\nПроверка одновременного чтения...")
    print(f"Продолжительность: {args.duration:.1f} секунд")

    results = {}
    threads = []
    start_event = threading.Event()

    try:
        # Создаём отдельный поток для каждой камеры.
        for index, cap in cameras:
            thread = threading.Thread(
                target=read_camera,
                args=(
                    index,
                    cap,
                    args.duration,
                    results,
                    start_event,
                ),
                name=f"Camera-{index}",
            )

            threads.append(thread)
            thread.start()

        # Одновременный старт всех потоков.
        start_event.set()

        for thread in threads:
            thread.join()

    finally:
        for _, cap in cameras:
            cap.release()

    print("\nРЕЗУЛЬТАТЫ")
    print("-" * 65)

    for index, _ in cameras:
        result = results.get(index)

        if result is None:
            print(f"Камера {index}: результат отсутствует")
            continue

        print(
            f"Камера {index}: "
            f"кадров={result['frames']}, "
            f"ошибок={result['errors']}, "
            f"FPS={result['fps']:.2f}"
        )

    print("-" * 65)
    print("\nДиагностика завершена.")


if __name__ == "__main__":
    main()
