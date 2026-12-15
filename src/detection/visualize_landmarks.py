
import argparse
from pathlib import Path

import cv2
import mediapipe as mp


# Соединения 21 ориентира кисти по топологии MediaPipe
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def draw_hand_landmarks(frame, landmarks):
    """Отображение ориентиров и костных соединений на кадре."""

    height, width = frame.shape[:2]

    points = []

    for landmark in landmarks:
        x = int(landmark.x * width)
        y = int(landmark.y * height)

        points.append((x, y))

    # Рисуем соединения
    for start_idx, end_idx in HAND_CONNECTIONS:
        cv2.line(
            frame,
            points[start_idx],
            points[end_idx],
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

    # Рисуем ключевые точки и их номера
    for idx, (x, y) in enumerate(points):
        cv2.circle(
            frame,
            (x, y),
            5,
            (0, 0, 255),
            -1,
            cv2.LINE_AA,
        )

        cv2.putText(
            frame,
            str(idx),
            (x + 6, y - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )


def visualize_video(
    input_path: str,
    output_path: str,
    model_path: str,
    show_video: bool = True,
):
    input_path = Path(input_path)
    output_path = Path(output_path)

    if not input_path.exists():
        raise FileNotFoundError(f"Видео не найдено: {input_path}")

    if not Path(model_path).exists():
        raise FileNotFoundError(f"Модель не найдена: {model_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(input_path))

    if not cap.isOpened():
        raise RuntimeError("Не удалось открыть входное видео")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if fps <= 0:
        fps = 30.0

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        str(output_path),
        fourcc,
        fps,
        (width, height),
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Не удалось создать выходное видео")

    Vision = mp.tasks.vision

    options = Vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=model_path
        ),
        running_mode=Vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    landmarker = Vision.HandLandmarker.create_from_options(options)

    frame_number = 0
    detected_frames = 0

    try:
        while True:
            success, frame = cap.read()

            if not success:
                break

            timestamp_ms = round(frame_number * 1000.0 / fps)

            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB,
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame,
            )

            result = landmarker.detect_for_video(
                mp_image,
                timestamp_ms,
            )

            if result.hand_landmarks:
                detected_frames += 1

                for hand_index, landmarks in enumerate(
                    result.hand_landmarks
                ):
                    draw_hand_landmarks(frame, landmarks)

                    cv2.putText(
                        frame,
                        f"Hand {hand_index + 1}",
                        (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 0),
                        2,
                    )

            else:
                cv2.putText(
                    frame,
                    "Hand not detected",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                )

            cv2.putText(
                frame,
                f"Frame: {frame_number}",
                (20, height - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )

            writer.write(frame)

            if show_video:
                cv2.imshow("Hand Landmark Visualization", frame)

                # ESC — завершить просмотр
                if cv2.waitKey(1) & 0xFF == 27:
                    break

            frame_number += 1

    finally:
        cap.release()
        writer.release()
        landmarker.close()

        if show_video:
            cv2.destroyAllWindows()

    print("\nВизуализация завершена.")
    print(f"Обработано кадров: {frame_number}")
    print(f"Кадров с обнаруженной кистью: {detected_frames}")

    if frame_number > 0:
        percentage = detected_frames / frame_number * 100
        print(f"Доля обнаружения: {percentage:.2f}%")

    print(f"Выходное видео: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Визуализация 21 ориентира кисти"
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Путь к входному видео",
    )

    parser.add_argument(
        "--output",
        default="data/processed/cam_1_visualized.mp4",
        help="Путь к выходному видео",
    )

    parser.add_argument(
        "--model",
        default="models/hand_landmarker.task",
        help="Путь к модели MediaPipe",
    )

    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Не отображать видео в отдельном окне",
    )

    args = parser.parse_args()

    visualize_video(
        input_path=args.input,
        output_path=args.output,
        model_path=args.model,
        show_video=not args.no_display,
    )


if __name__ == "__main__":
    main()