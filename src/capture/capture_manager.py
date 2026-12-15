from __future__ import annotations

import csv
import json
import threading
import time

from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

import cv2


@dataclass
class CameraConfig:
    """Настройки одного канала видеозахвата."""

    camera_id: str
    device_index: int
    width: int = 640
    height: int = 480
    fps: int = 30
    fourcc: str = "MJPG"


class CameraWorker(threading.Thread):
    """
    Независимый поток захвата одной камеры.

    Получает кадры, передаёт их в GUI и при активной записи
    сохраняет видео и временные метки.
    """

    def __init__(
        self,
        config: CameraConfig,
        manager: "CaptureManager",
    ):
        super().__init__(daemon=True)

        self.config = config
        self.manager = manager

        self.stop_event = threading.Event()

        self.cap = None
        self.video_writer = None
        self.csv_file = None
        self.csv_writer = None

        self.frame_index = 0
        self.recording_session_id = None

        self.frames_captured = 0
        self.frames_recorded = 0
        self.recorded_frame_index = 0
        self.read_errors = 0

    def _notify(self, message: str):
        if self.manager.status_callback:
            self.manager.status_callback(
                self.config.camera_id,
                message,
            )

    def _open_camera(self) -> bool:
        """Открывает камеру и устанавливает запрошенные параметры."""

        self._notify(
            f"Подключение к камере {self.config.device_index}..."
        )

        self.cap = cv2.VideoCapture(
            self.config.device_index,
            cv2.CAP_DSHOW,
        )

        if not self.cap.isOpened():
            self._notify("Ошибка: камера недоступна.")
            return False

        self.cap.set(
            cv2.CAP_PROP_FOURCC,
            cv2.VideoWriter_fourcc(*self.config.fourcc),
        )
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.config.fps)

        # Уменьшаем очередь буферизованных кадров, если поддерживается.
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        actual_width = int(
            self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        )
        actual_height = int(
            self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )
        actual_fps = self.cap.get(cv2.CAP_PROP_FPS)

        actual_fourcc_value = int(
            self.cap.get(cv2.CAP_PROP_FOURCC)
        )
        actual_fourcc = "".join(
            chr((actual_fourcc_value >> (8 * i)) & 0xFF)
            for i in range(4)
        )

        self._notify(
            f"Подключена: {actual_width}x{actual_height}, "
            f"{actual_fps:.1f} FPS, {actual_fourcc}"
        )

        return True

    def _open_recording_files(
        self,
        output_dir: Path,
        start_ns: int,
    ) -> bool:
        """Создаёт видеофайл и CSV для текущей камеры."""

        output_dir.mkdir(parents=True, exist_ok=True)

        video_path = output_dir / f"{self.config.camera_id}.mp4"
        csv_path = output_dir / (
            f"{self.config.camera_id}_timestamps.csv"
        )

        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        actual_fps = self.cap.get(cv2.CAP_PROP_FPS)
        if actual_fps <= 0:
            actual_fps = self.config.fps

        codec = cv2.VideoWriter_fourcc(*"mp4v")

        self.video_writer = cv2.VideoWriter(
            str(video_path),
            codec,
            actual_fps,
            (width, height),
        )

        if not self.video_writer.isOpened():
            self.video_writer.release()
            self.video_writer = None
            self._notify("Ошибка создания видеофайла.")
            return False

        self.csv_file = open(
            csv_path,
            "w",
            newline="",
            encoding="utf-8",
        )

        self.csv_writer = csv.writer(self.csv_file)

        self.csv_writer.writerow([
            "frame_number",
            "timestamp_ns",
            "elapsed_ms",
        ])

        self.recorded_frame_index = 0
        self.recording_session_id = self.manager.session_id

        self._notify("Идёт запись.")

        return True

    def _close_recording_files(self):
        """Корректно закрывает файлы записи."""

        if self.video_writer is not None:
            self.video_writer.release()
            self.video_writer = None

        if self.csv_file is not None:
            self.csv_file.flush()
            self.csv_file.close()
            self.csv_file = None
            self.csv_writer = None

        self.recording_session_id = None

        if self.manager.status_callback:
            self._notify("Запись остановлена.")

    def _process_recording(
        self,
        frame,
        timestamp_ns: int,
    ):
        """Обрабатывает кадр с точки зрения текущей записи."""

        session = self.manager.get_recording_state()

        if session is None:
            if self.video_writer is not None:
                self._close_recording_files()
            return

        session_id = session["session_id"]

        if timestamp_ns < session["start_ns"]:
            return

        # Если началась новая сессия, закрываем предыдущую.
        if (
            self.recording_session_id is not None
            and self.recording_session_id != session_id
        ):
            self._close_recording_files()

        if self.video_writer is None:
            success = self._open_recording_files(
                Path(session["output_dir"]),
                session["start_ns"],
            )

            if not success:
                return

        self.video_writer.write(frame)

        elapsed_ms = (
            timestamp_ns - session["start_ns"]
        ) / 1_000_000

        self.csv_writer.writerow([
            self.recorded_frame_index,
            timestamp_ns,
            f"{elapsed_ms:.3f}",
        ])

        self.recorded_frame_index += 1
        self.frames_recorded += 1

    def run(self):
        """Основной цикл захвата кадров."""

        try:
            if not self._open_camera():
                return

            while not self.stop_event.is_set():

                # grab() получает кадр без немедленного декодирования.
                grabbed = self.cap.grab()

                # Метка времени относится к моменту получения кадра
                # приложением, а не к моменту экспозиции сенсора.
                timestamp_ns = time.perf_counter_ns()

                if not grabbed:
                    self.read_errors += 1
                    time.sleep(0.005)
                    continue

                success, frame = self.cap.retrieve()

                if not success or frame is None:
                    self.read_errors += 1
                    continue

                self.frame_index += 1
                self.frames_captured += 1

                # Передача кадра в интерфейс.
                if self.manager.frame_callback:
                    self.manager.frame_callback(
                        self.config.camera_id,
                        frame.copy(),
                        timestamp_ns,
                    )

                # Запись видео и временной метки.
                self._process_recording(
                    frame,
                    timestamp_ns,
                )

        except Exception as error:
            self._notify(f"Ошибка захвата: {error}")

        finally:
            self._close_recording_files()

            if self.cap is not None:
                self.cap.release()
                self.cap = None

            self._notify("Камера отключена.")


class CaptureManager:
    """
    Управляет несколькими независимыми каналами захвата.

    Поддерживает:
    - запуск и остановку камер;
    - передачу кадров в GUI;
    - общую программную точку начала записи;
    - ручную и автоматическую остановку записи;
    - сохранение видео и CSV временных меток.
    """

    def __init__(
        self,
        frame_callback: Callable | None = None,
        status_callback: Callable | None = None,
    ):
        self.frame_callback = frame_callback
        self.status_callback = status_callback

        self.workers: dict[str, CameraWorker] = {}

        self.lock = threading.Lock()

        self.recording_active = False
        self.recording_session = None
        self.session_id = 0

        self.duration_timer = None
        self.metadata_path = None

    def start_cameras(
        self,
        configs: list[CameraConfig],
    ):
        """Запускает потоки захвата для заданных камер."""

        if self.workers:
            raise RuntimeError(
                "Сначала необходимо остановить предыдущие камеры."
            )

        if not configs:
            raise ValueError("Список камер пуст.")

        camera_ids = [config.camera_id for config in configs]

        if len(camera_ids) != len(set(camera_ids)):
            raise ValueError("Идентификаторы камер должны быть уникальны.")

        for config in configs:
            worker = CameraWorker(config, self)
            self.workers[config.camera_id] = worker

        for worker in self.workers.values():
            worker.start()

    def start_recording(
        self,
        output_dir: str | Path,
        duration_s: float | None = None,
    ):
        """
        Запускает запись всех активных камер.

        duration_s:
            Число секунд для автоматической остановки.
            None означает ручную остановку.
        """

        if not self.workers:
            raise RuntimeError("Сначала запустите камеры.")

        if not any(worker.is_alive() for worker in self.workers.values()):
            raise RuntimeError("Нет работающих камер.")

        if duration_s is not None and duration_s <= 0:
            raise ValueError("Длительность должна быть больше нуля.")

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        with self.lock:
            if self.recording_active:
                raise RuntimeError("Запись уже выполняется.")

            self.session_id += 1

            # Небольшой запас времени для перехода потоков
            # в режим записи.
            start_ns = time.perf_counter_ns() + 250_000_000

            self.recording_active = True

            self.recording_session = {
                "session_id": self.session_id,
                "start_ns": start_ns,
                "output_dir": str(output_dir),
            }

        self.metadata_path = output_dir / "capture_metadata.json"

        metadata = {
            "created_at": datetime.now().isoformat(),
            "start_timestamp_ns": start_ns,
            "duration_s": duration_s,
            "cameras": [
                asdict(worker.config)
                for worker in self.workers.values()
                if worker.is_alive()
            ],
            "timestamp_description": (
                "Host monotonic timestamp recorded after "
                "successful VideoCapture.grab(). "
                "Not a sensor exposure timestamp."
            ),
        }

        self._write_metadata(metadata)

        if duration_s is not None:
            self.duration_timer = threading.Timer(
                duration_s,
                self.stop_recording,
            )
            self.duration_timer.daemon = True
            self.duration_timer.start()

        if self.status_callback:
            self.status_callback(
                "all",
                "Запись запущена.",
            )

    def get_recording_state(self):
        """Возвращает копию состояния записи для потока камеры."""

        with self.lock:
            if not self.recording_active:
                return None

            return self.recording_session.copy()

    def stop_recording(self):
        """Останавливает запись на всех каналах."""

        with self.lock:
            if not self.recording_active:
                return

            self.recording_active = False
            self.recording_session = None

        if self.duration_timer is not None:
            self.duration_timer.cancel()
            self.duration_timer = None

        if self.metadata_path is not None:
            metadata = {
                "stopped_at": datetime.now().isoformat(),
                "stop_timestamp_ns": time.perf_counter_ns(),
                "camera_statistics": {
                    camera_id: {
                        "frames_captured": worker.frames_captured,
                        "frames_recorded": worker.frames_recorded,
                        "read_errors": worker.read_errors,
                    }
                    for camera_id, worker in self.workers.items()
                },
            }

            self._write_metadata(metadata, append=True)

        if self.status_callback:
            self.status_callback(
                "all",
                "Остановка записи запрошена.",
            )

    def _write_metadata(
        self,
        data: dict,
        append: bool = False,
    ):
        """Сохраняет служебную информацию в JSON."""

        if self.metadata_path is None:
            return

        if append and self.metadata_path.exists():
            with open(
                self.metadata_path,
                "r",
                encoding="utf-8",
            ) as file:
                existing = json.load(file)

            existing.update(data)
            data = existing

        with open(
            self.metadata_path,
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                data,
                file,
                ensure_ascii=False,
                indent=4,
            )

    def stop_cameras(self):
        """Останавливает все потоки захвата."""

        self.stop_recording()

        for worker in self.workers.values():
            worker.stop_event.set()

        for worker in self.workers.values():
            worker.join(timeout=5)

        self.workers.clear()

        if self.status_callback:
            self.status_callback(
                "all",
                "Все камеры остановлены.",
            )