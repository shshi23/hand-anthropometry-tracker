import argparse
import time

import cv2


def main():
    parser = argparse.ArgumentParser(
        description="Диагностика USB-камер"
    )

    parser.add_argument("--max-index", type=int, default=9)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--fourcc", type=str, default="MJPG")
    parser.add_argument("--duration", type=float, default=8.0)

    args = parser.parse_args()

    if len(args.fourcc) != 4:
        parser.error("--fourcc должен содержать 4 символа")

    cameras = []

    print("Поиск подключённых камер...")

    for index in range(args.max_index + 1):
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)

        if cap.isOpened():
            cameras.append((index, cap))
            print(f"Найдена камера: индекс {index}")
        else:
            cap.release()

    if not cameras:
        print("Камеры не обнаружены.")
        return

    fourcc = cv2.VideoWriter_fourcc(*args.fourcc)

    print(f"\nЗапрашиваемый режим:")
    print(f"Разрешение: {args.width}x{args.height}")
    print(f"FPS: {args.fps}")
    print(f"FOURCC: {args.fourcc}")

    for index, cap in cameras:
        cap.set(cv2.CAP_PROP_FOURCC, fourcc)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        cap.set(cv2.CAP_PROP_FPS, args.fps)

    print("\nФактические параметры:")

    for index, cap in cameras:
        width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        fps = cap.get(cv2.CAP_PROP_FPS)

        actual_fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
        fourcc_text = "".join(
            chr((actual_fourcc >> (8 * i)) & 0xFF)
            for i in range(4)
        )

        print(
            f"Камера {index}: "
            f"{width:.0f}x{height:.0f}, "
            f"{fps:.1f} FPS, "
            f"FOURCC={fourcc_text}"
        )

    print("\nПроверка одновременного чтения...")

    frame_counts = {index: 0 for index, _ in cameras}
    errors = {index: 0 for index, _ in cameras}

    start = time.perf_counter()

    while time.perf_counter() - start < args.duration:
        for index, cap in cameras:
            ret, frame = cap.read()

            if ret and frame is not None:
                frame_counts[index] += 1
            else:
                errors[index] += 1

    elapsed = time.perf_counter() - start

    print("\nРЕЗУЛЬТАТЫ")
    print(f"Время тестирования: {elapsed:.2f} с")

    for index, _ in cameras:
        measured_fps = frame_counts[index] / elapsed

        print(
            f"Камера {index}: "
            f"кадров={frame_counts[index]}, "
            f"ошибок={errors[index]}, "
            f"фактический FPS={measured_fps:.2f}"
        )

    for _, cap in cameras:
        cap.release()

    print("\nДиагностика завершена.")


if __name__ == "__main__":
    main()
