import argparse
import csv
from pathlib import Path

import cv2
import mediapipe as mp


class HandDetector:
    """Обнаружение 21 ключевой точки кисти на видеозаписи."""

    def __init__(
        self,
        model_path: str,
        num_hands: int = 1,
        detection_confidence: float = 0.5,
        presence_confidence: float = 0.5,
        tracking_confidence: float = 0.5,
    ):
        self.model_path = model_path

        BaseOptions = mp.tasks.BaseOptions
        Vision = mp.tasks.vision

        options = Vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=Vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=detection_confidence,
            min_hand_presence_confidence=presence_confidence,
            min_tracking_confidence=tracking_confidence,
        )

        self.landmarker = Vision.HandLandmarker.create_from_options(
            options
        )

    def process_video(self, video_path: str, output_csv: str):
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise RuntimeError(f"Не удалось открыть видео: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 30.0

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        output_path = Path(output_csv)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        frame_number = 0
        detected_frames = 0

        with output_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)

            writer.writerow([
                "frame_number",
                "timestamp_ms",
                "hand_index",
                "landmark_id",
                "x_px",
                "y_px",
                "z_normalized",
                "x_normalized",
                "y_normalized",
            ])

            while True:
                success, frame = cap.read()

                if not success:
                    break

                timestamp_ms = round(frame_number * 1000.0 / fps)

                rgb_frame = cv2.cvtColor(
                    frame, cv2.COLOR_BGR2RGB
                )

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame,
                )

                result = self.landmarker.detect_for_video(
                    mp_image,
                    timestamp_ms,
                )

                if result.hand_landmarks:
                    detected_frames += 1

                    for hand_index, landmarks in enumerate(
                        result.hand_landmarks
                    ):
                        for landmark_id, point in enumerate(landmarks):
                            x_px = point.x * width
                            y_px = point.y * height

                            writer.writerow([
                                frame_number,
                                timestamp_ms,
                                hand_index,
                                landmark_id,
                                round(x_px, 3),
                                round(y_px, 3),
                                round(point.z, 6),
                                round(point.x, 6),
                                round(point.y, 6),
                            ])

                frame_number += 1

        cap.release()

        print("Обработка завершена.")
        print(f"Видео: {video_path}")
        print(f"Размер кадра: {width}x{height}")
        print(f"FPS видео: {fps:.3f}")
        print(f"Всего кадров: {frame_number}")
        print(f"Кадров с обнаруженной кистью: {detected_frames}")
        print(f"Результат: {output_path}")

    def close(self):
        self.landmarker.close()


def main():
    parser = argparse.ArgumentParser(
        description="Извлечение 21 ориентира кисти из видео"
    )

    parser.add_argument("--input", required=True, help="Входной MP4")
    parser.add_argument(
        "--output",
        default="data/processed/hand_landmarks.csv",
        help="Выходной CSV",
    )
    parser.add_argument(
        "--model",
        default="models/hand_landmarker.task",
        help="Путь к модели MediaPipe",
    )

    args = parser.parse_args()

    detector = HandDetector(args.model)

    try:
        detector.process_video(args.input, args.output)
    finally:
        detector.close()


if __name__ == "__main__":
    main()
