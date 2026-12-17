from __future__ import annotations

import csv
from functools import wraps
import json
import queue
import threading
import time

from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

import cv2


PREVIEW_WIDTH = 320
PREVIEW_HEIGHT = 180
PREVIEW_INTERVAL_NS = 100_000_000  # 10 FPS

CSV_FLUSH_EVERY = 60
CAMERA_BACKEND = cv2.CAP_DSHOW

VIDEO_EXTENSION = ".avi"
VIDEO_CODEC = "MJPG"


@dataclass
class CameraConfig:
    """Настройки одного канала видеозахвата."""

    camera_id: str
    device_index: int
    width: int = 1280
    height: int = 720
    fps: int = 30
    fourcc: str = "MJPG"


class CameraWorker(threading.Thread):
    """
    Независимый поток захвата одной камеры.

    Захват и запись идут в одном потоке. Превью для GUI ограничено
    по частоте и размеру и не блокирует захват.

    VideoWriter создаётся с номинальным FPS из конфига. Чтобы видео
    не было ускоренным при недоборе фактического FPS, временная шкала
    компенсируется дублированием/пропуском кадров в _process_recording.
    """

    def __init__(
        self,
        config: CameraConfig,
        manager: "CaptureManager",
    ):
        super().__init__(daemon=True, name=f"Capture-{config.camera_id}")

        self.config = config
        self.manager = manager

        self.stop_event = threading.Event()

        self.cap = None
        self.video_writer = None
        self.csv_file = None
        self.csv_writer = None

        self.frame_index = 0
        self.recording_session_id = None

        self.last_preview_ns = 0
        self.io_lock = threading.RLock()
        self.latest = None
        self.error = None
        self.previous = None
        self.actual = {}
        self.inputs = 0
        self.input_start = self.input_end = None
        self.offset = 0

        self.frames_captured = 0
        self.frames_recorded = 0
        self.frames_dropped = 0
        self.frames_duplicated = 0
        self.recorded_frame_index = 0
        self.read_errors = 0

        self.first_capture_ns = None
        self.last_capture_ns = None

        self.record_fps_used = None

        self.first_recorded_ns = None
        self.last_recorded_ns = None

    def _notify(self, message: str):
        if self.manager.status_callback:
            self.manager.status_callback(
                self.config.camera_id,
                message,
            )

    def _open_camera(self) -> bool:
        """Открывает камеру и устанавливает запрошенные параметры."""

        self._notify(f"Подключение к камере {self.config.device_index}...")

        self.cap = cv2.VideoCapture(
            self.config.device_index,
            CAMERA_BACKEND,
        )

        if not self.cap.isOpened():
            self._notify("Ошибка: камера недоступна.")
            return False

        requested_fourcc = cv2.VideoWriter_fourcc(*self.config.fourcc)

        # 1. Сначала FOURCC.
        self.cap.set(cv2.CAP_PROP_FOURCC, requested_fourcc)

        # 2. Затем разрешение и FPS.
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.config.fps)

        # 3. Повторно подтверждаем FOURCC, чтобы драйвер не откатил
        #    его на YUY2 при согласовании разрешения.
        self.cap.set(cv2.CAP_PROP_FOURCC, requested_fourcc)

        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        nominal_fps = self.cap.get(cv2.CAP_PROP_FPS)

        fourcc_value = int(self.cap.get(cv2.CAP_PROP_FOURCC))
        actual_fourcc = "".join(chr((fourcc_value >> (8 * i)) & 0xFF) for i in range(4))

        self._notify(
            f"Подключена: {actual_width}x{actual_height}, "
            f"номинал {nominal_fps:.1f} FPS, {actual_fourcc}"
        )

        self.actual = dict(
            width=actual_width,
            height=actual_height,
            fps=nominal_fps,
            fourcc=actual_fourcc,
        )
        if actual_fourcc != self.config.fourcc:
            self._notify(
                f"Предупреждение: запрошен {self.config.fourcc}, "
                f"получен {actual_fourcc}"
            )

        return True

    def _open_recording_files(
        self,
        output_dir: Path,
        start_ns: int,
    ) -> bool:
        """Создаёт видеофайл и CSV для текущей камеры."""

        output_dir.mkdir(parents=True, exist_ok=True)

        video_path = output_dir / (f"{self.config.camera_id}{VIDEO_EXTENSION}")
        csv_path = output_dir / (f"{self.config.camera_id}_timestamps.csv")

        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Номинальный FPS из конфига. Неравномерность фактического
        # потока компенсируется дублированием/пропуском кадров.
        record_fps = float(self.config.fps)
        self.record_fps_used = record_fps

        codec = cv2.VideoWriter_fourcc(*VIDEO_CODEC)

        self.video_writer = cv2.VideoWriter(
            str(video_path),
            codec,
            record_fps,
            (width, height),
        )

        if not self.video_writer.isOpened():
            self.video_writer.release()
            self.video_writer = None
            self.record_fps_used = None
            self._notify("Ошибка создания видеофайла.")
            return False

        self.csv_file = open(
            csv_path,
            "w",
            newline="",
            encoding="utf-8",
        )

        self.csv_writer = csv.writer(self.csv_file)

        self.csv_writer.writerow(
            [
                "frame_number",
                "timestamp_ns",
                "elapsed_ms",
                "source_frame_number",
                "cfr_ns",
                "is_duplicate",
                "session_slot",
            ]
        )

        self.recorded_frame_index = 0
        self.recording_session_id = self.manager.session_id

        self.first_recorded_ns = None
        self.last_recorded_ns = None

        self._notify(
            f"Идёт запись (FPS={record_fps:.2f}, {VIDEO_CODEC}/{VIDEO_EXTENSION})."
        )

        return True

    def _close_recording_files(self):
        """Корректно закрывает файлы записи."""

        writer, stream = self.video_writer, self.csv_file
        self.video_writer = self.csv_file = self.csv_writer = None
        self.recording_session_id = None
        try:
            if writer is not None:
                writer.release()
        finally:
            if stream is not None:
                stream.close()

    def reset_session(self):
        with self.io_lock:
            self.frames_recorded = self.frames_dropped = self.frames_duplicated = 0
            self.recorded_frame_index = self.inputs = self.offset = 0
            self.error = self.previous = self.record_fps_used = None
            self.first_recorded_ns = self.last_recorded_ns = None
            self.input_start = self.input_end = None
            self.initial_errors = self.read_errors

    def _write(self, duplicate):
        frame, source_ts, source, start = self.previous
        frame_number = self.frames_recorded
        session_slot = frame_number + self.offset
        cfr_ns = round(session_slot * 1_000_000_000 / self.config.fps)
        if not self.video_writer.isOpened():
            raise OSError("Видеопоток записи закрыт")
        self.video_writer.write(frame)
        self.csv_writer.writerow(
            [
                frame_number,
                source_ts,
                f"{cfr_ns / 1e6:.6f}",
                source,
                cfr_ns,
                int(duplicate),
                session_slot,
            ]
        )
        self.frames_recorded += 1
        self.recorded_frame_index = self.frames_recorded
        self.frames_duplicated += int(duplicate)
        if self.first_recorded_ns is None:
            self.first_recorded_ns = source_ts
        self.last_recorded_ns = source_ts
        if self.frames_recorded % CSV_FLUSH_EVERY == 0:
            self.csv_file.flush()

    def _fill(self, until):
        if self.previous is not None:
            while self.frames_recorded + self.offset < until:
                self._write(True)

    def _process_recording(self, frame, timestamp_ns):
        with self.io_lock:
            session = self.manager.get_recording_state()
            if not session or self.error:
                return
            start = session["start_ns"]
            if timestamp_ns < start or timestamp_ns >= session.get("end_ns", 2**63):
                return
            try:
                if self.inputs == 0:
                    self.input_start = timestamp_ns
                self.input_end = timestamp_ns
                self.inputs += 1
                slot = (timestamp_ns - start) * self.config.fps // 1_000_000_000
                if self.video_writer is None:
                    self.offset = slot
                    if not self._open_recording_files(
                        Path(session["output_dir"]), start
                    ):
                        raise OSError("Не удалось открыть AVI")
                expected_height = int(self.actual.get("height", self.config.height))
                expected_width = int(self.actual.get("width", self.config.width))
                if (
                    frame.shape != (expected_height, expected_width, 3)
                    or str(frame.dtype) != "uint8"
                ):
                    raise ValueError("Неверный формат или размер кадра")
                if slot < self.frames_recorded + self.offset:
                    self.frames_dropped += 1
                    return
                self._fill(slot)
                self.previous = frame, timestamp_ns, self.frame_index, start
                self._write(False)
            except Exception as exc:
                self.error = str(exc)
                self._notify("Ошибка записи: " + self.error)

    def finish(self, session, stop):
        with self.io_lock:
            try:
                try:
                    if not self.error:
                        self._fill(
                            (
                                (stop - session["start_ns"]) * self.config.fps
                                + 999_999_999
                            )
                            // 1_000_000_000
                        )
                finally:
                    self._close_recording_files()
                path = Path(session["output_dir"]) / f"{self.config.camera_id}.avi"
                if not self.frames_recorded:
                    raise ValueError("Нет кадров")
                video = cv2.VideoCapture(str(path))
                try:
                    if (
                        not video.isOpened()
                        or int(video.get(cv2.CAP_PROP_FRAME_COUNT))
                        != self.frames_recorded
                    ):
                        raise IOError("Число кадров AVI не совпало со счётчиком")
                finally:
                    video.release()
            except Exception as exc:
                self.error = self.error or str(exc)
            self.previous = None
            if self.error:
                self._notify("Ошибка: " + self.error)
            return self.get_statistics()

    def _emit_preview(self, frame, timestamp_ns: int):
        """Отдаёт уменьшенный кадр в GUI с ограниченной частотой."""

        if self.manager.frame_callback is None:
            return

        if timestamp_ns - self.last_preview_ns < PREVIEW_INTERVAL_NS:
            return

        preview = cv2.resize(
            frame,
            (PREVIEW_WIDTH, PREVIEW_HEIGHT),
            interpolation=cv2.INTER_AREA,
        )

        self.manager.frame_callback(
            self.config.camera_id,
            preview,
            timestamp_ns,
        )

        self.last_preview_ns = timestamp_ns

    def run(self):
        """Основной цикл захвата кадров."""

        try:
            if not self._open_camera():
                return

            while not self.stop_event.is_set():
                grabbed = self.cap.grab()
                timestamp_ns = time.perf_counter_ns()

                if not grabbed:
                    self.read_errors += 1
                    time.sleep(0.005)
                    continue

                success, frame = self.cap.retrieve()

                if not success or frame is None:
                    self.read_errors += 1
                    continue

                self.latest = (timestamp_ns, frame)
                self.frame_index += 1
                self.frames_captured += 1

                if self.first_capture_ns is None:
                    self.first_capture_ns = timestamp_ns
                self.last_capture_ns = timestamp_ns

                # Сначала запись — она не должна зависеть от GUI.
                self._process_recording(frame, timestamp_ns)

                # Затем превью — с ограничением частоты и размера.
                self._emit_preview(frame, timestamp_ns)

        except Exception as error:
            self._notify(f"Ошибка захвата: {error}")

        finally:
            with self.io_lock:
                if self.video_writer is not None:
                    self.error = self.error or "Поток остановлен во время записи"
                self._close_recording_files()
            if self.cap is not None:
                self.cap.release()
                self.cap = None

            self._notify("Камера отключена.")

    def get_statistics(self) -> dict:
        """Возвращает статистику по каналу для метаданных."""

        capture_fps = 0.0
        if self.inputs > 1 and self.input_end > self.input_start:
            capture_fps = (self.inputs - 1) * 1e9 / (self.input_end - self.input_start)
        recording_fps = self.record_fps_used or 0
        recording_span_s = max(0, self.frames_recorded - 1) / self.config.fps

        return {
            "frames_captured": self.inputs,
            "lifetime_frames": self.frames_captured,
            "actual": self.actual,
            "error": self.error,
            "first_slot": self.offset,
            "first_source_ns": self.first_recorded_ns,
            "last_source_ns": self.last_recorded_ns,
            "frames_recorded": self.frames_recorded,
            "frames_dropped": self.frames_dropped,
            "frames_duplicated": self.frames_duplicated,
            "read_errors": self.read_errors - getattr(self, "initial_errors", 0),
            "actual_capture_fps": round(capture_fps, 2),
            "average_recording_fps": round(recording_fps, 2),
            "recording_frame_span_s": round(recording_span_s, 3),
            "record_fps_used": (
                round(self.record_fps_used, 2)
                if self.record_fps_used is not None
                else None
            ),
            "recording_timebase": "nominal_cfr_with_compensation",
            "video_timestamps": "CFR; use cfr_ns/session_slot for cross-camera alignment",
            "source_timestamp_column": "timestamp_ns",
            "cfr_timestamp_column": "cfr_ns",
            "cfr_timestamp_definition": (
                "Nominal session timeline: session_slot / configured FPS. "
                "Identical across cameras for the same session slot."
            ),
        }


def serialized(method):
    @wraps(method)
    def call(self, *args, **kwargs):
        with self.lifecycle:
            return method(self, *args, **kwargs)

    return call


class CaptureManager:
    """
    Управляет несколькими независимыми каналами захвата.

    Поддерживает:
    - запуск и остановку камер;
    - передачу превью-кадров в GUI через очередь (без блокировки захвата);
    - общую программную точку начала записи;
    - ручную и автоматическую остановку записи;
    - сохранение видео (MJPG/AVI) и CSV временных меток;
    - запись с номинальным FPS и компенсацией неравномерности
      дублированием/пропуском кадров.
    """

    def __init__(
        self,
        frame_callback: Callable | None = None,
        status_callback: Callable | None = None,
    ):
        self.frame_callback = frame_callback
        self.status_callback = status_callback

        self.workers: dict[str, CameraWorker] = {}
        self.preview_queues: dict[str, queue.Queue] = {}

        self.lifecycle = threading.RLock()
        self.lock = threading.Lock()

        self.recording_active = False
        self.recording_session = None
        self.session_id = 0

        self.duration_timer = None
        self.metadata_path = None

    @property
    def lifecycle_busy(self):
        if not self.lifecycle.acquire(blocking=False):
            return True
        self.lifecycle.release()
        return False

    @serialized
    def start_cameras(self, configs: list[CameraConfig]):
        """Запускает потоки захвата для заданных камер."""

        if self.workers:
            raise RuntimeError("Сначала необходимо остановить предыдущие камеры.")

        if any(
            c.fps <= 0 or min(c.width, c.height) <= 0 or c.width % 2 or c.height % 2
            for c in configs
        ):
            raise ValueError("Проверьте размеры и FPS камер")
        if not configs:
            raise ValueError("Список камер пуст.")

        camera_ids = [config.camera_id for config in configs]

        if len(camera_ids) != len(set(camera_ids)):
            raise ValueError("Идентификаторы камер должны быть уникальны.")

        for config in configs:
            worker = CameraWorker(config, self)
            self.workers[config.camera_id] = worker
            self.preview_queues[config.camera_id] = queue.Queue(maxsize=1)

        for worker in self.workers.values():
            worker.start()

    @serialized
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

        active_workers = [
            worker
            for worker in self.workers.values()
            if worker.is_alive() and worker.latest is not None
        ]

        if len(active_workers) != len(self.workers):
            raise RuntimeError("Не все камеры работают. Запись не запущена.")

        if duration_s is not None and duration_s <= 0:
            raise ValueError("Длительность должна быть больше нуля.")

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        if self.recording_active:
            raise RuntimeError("Идёт запись")
        if (
            any(output_dir.glob("*.avi"))
            or any(output_dir.glob("*_timestamps.csv"))
            or (output_dir / "capture_metadata.json").exists()
        ):
            raise FileExistsError("Выберите новую папку")
        for worker in active_workers:
            worker.reset_session()
        with self.lock:
            if self.recording_active:
                raise RuntimeError("Запись уже выполняется.")

            self.session_id += 1
            start_ns = time.perf_counter_ns() + 250_000_000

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
            "session_id": self.session_id,
            "csv_version": 2,
            "cameras": [asdict(worker.config) for worker in active_workers],
            "video": {
                "container": "avi",
                "extension": VIDEO_EXTENSION,
                "codec": VIDEO_CODEC,
                "frame_rate_mode": "CFR",
                "fps_source": "config.fps",
                "timebase_compensation": ("duplicate/skip frames to match real time"),
                "timestamp_source": "time.perf_counter_ns",
                "timestamp_precision_csv": "nanoseconds",
            },
            "timestamp_description": (
                "Host monotonic timestamp recorded immediately after "
                "successful VideoCapture.grab(). It is not a sensor "
                "exposure timestamp and does not provide hardware "
                "synchronization between cameras."
            ),
        }

        if duration_s is not None:
            self.recording_session["end_ns"] = start_ns + round(duration_s * 1e9)
        self._write_metadata(metadata)
        with self.lock:
            self.recording_active = True

        if duration_s is not None:
            self.duration_timer = threading.Timer(
                max(
                    0, (self.recording_session["end_ns"] - time.perf_counter_ns()) / 1e9
                ),
                self.stop_recording,
                args=(self.session_id,),
            )
            self.duration_timer.daemon = True
            self.duration_timer.start()

        if self.status_callback:
            self.status_callback("all", "Запись запущена (CFR).")

    def get_recording_state(self):
        """Возвращает копию состояния записи для потока камеры."""

        with self.lock:
            if not self.recording_active:
                return None

            return self.recording_session.copy()

    @serialized
    def stop_recording(self, expected=None):
        if expected is not None and expected != self.session_id:
            return
        """Останавливает запись на всех каналах."""

        with self.lock:
            if not self.recording_active:
                return

            session = self.recording_session
            stop_ns = min(time.perf_counter_ns(), session.get("end_ns", 2**63))
            self.recording_active = False
            self.recording_session = None

        if self.duration_timer is not None:
            self.duration_timer.cancel()
            self.duration_timer = None

        stop_ns = max(stop_ns, session["start_ns"])

        if self.metadata_path is not None:
            metadata_update = {
                "stopped_at": datetime.now().isoformat(),
                "stop_timestamp_ns": stop_ns,
                "session_duration_s": (
                    (stop_ns - int(session["start_ns"])) / 1_000_000_000
                    if session is not None
                    else None
                ),
                "camera_statistics": {
                    camera_id: worker.finish(session, stop_ns)
                    for camera_id, worker in self.workers.items()
                },
            }

            metadata_update["valid"] = all(not w.error for w in self.workers.values())
            try:
                self._write_metadata(metadata_update, append=True)
            except OSError as exc:
                if self.status_callback:
                    self.status_callback("all", f"Ошибка метаданных: {exc}")
                for w in self.workers.values():
                    w.error = w.error or "Ошибка метаданных"
                return

        if self.status_callback:
            self.status_callback("all", "Запись остановлена.")

    def _write_metadata(
        self,
        data: dict,
        append: bool = False,
    ):
        """Сохраняет служебную информацию в JSON."""

        if self.metadata_path is None:
            return

        if append and self.metadata_path.exists():
            try:
                with open(
                    self.metadata_path,
                    "r",
                    encoding="utf-8",
                ) as file:
                    existing = json.load(file)
                existing.update(data)
                data = existing
            except (OSError, json.JSONDecodeError):
                pass

        temporary_path = self.metadata_path.with_suffix(".tmp")

        with open(
            temporary_path,
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                data,
                file,
                ensure_ascii=False,
                indent=4,
            )

        temporary_path.replace(self.metadata_path)

    @serialized
    def stop_cameras(self):
        """Останавливает все потоки захвата."""

        self.stop_recording()

        for worker in self.workers.values():
            worker.stop_event.set()

        for worker in self.workers.values():
            worker.join(timeout=10)

        still_alive = [
            camera_id for camera_id, worker in self.workers.items() if worker.is_alive()
        ]

        if still_alive and self.status_callback:
            self.status_callback(
                "all",
                "Не удалось штатно остановить потоки: " + ", ".join(still_alive),
            )

        if still_alive:
            raise RuntimeError(str(still_alive))
        self.workers.clear()
        self.preview_queues.clear()

        if self.status_callback:
            self.status_callback("all", "Все камеры остановлены.")
