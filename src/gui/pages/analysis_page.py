from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from PyQt6.QtCore import QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QComboBox,
    QTextEdit, QProgressBar, QMessageBox
)


def project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def find_recordings() -> list[Path]:
    root = project_root() / "data" / "recordings"
    if not root.exists():
        return []
    found = []
    for folder in sorted(root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if folder.is_dir() and all((folder / f"cam_{i}_timestamps.csv").is_file()
                                   for i in range(1, 5)):
            if all(any((folder / f"cam_{i}{ext}").is_file()
                       for ext in (".avi", ".mp4")) for i in range(1, 5)):
                found.append(folder)
    return found


class PipelineWorker(QThread):
    log = pyqtSignal(str)
    stage = pyqtSignal(int, str)
    succeeded = pyqtSignal(str)
    failed = pyqtSignal(str)

    def __init__(self, recording: Path):
        super().__init__()
        self.recording = recording
        self.root = project_root()
        self.output = self.root / "data" / "processed" / recording.name

    def run_command(self, command: list[str], label: str):
        self.log.emit(f"\n▶ {label}")
        self.log.emit("$ " + subprocess.list2cmdline(command))
        # Force UTF-8 in child Python processes so Windows does not
        # render Russian progress messages using an incompatible code page.
        child_env = os.environ.copy()
        child_env["PYTHONIOENCODING"] = "utf-8"
        child_env["PYTHONUTF8"] = "1"
        child_env["PYTHONUNBUFFERED"] = "1"
        process = subprocess.Popen(
            command, cwd=self.root, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, encoding="utf-8",
            errors="replace", bufsize=1, env=child_env
        )
        assert process.stdout is not None
        for line in process.stdout:
            self.log.emit(line.rstrip())
        code = process.wait()
        if code != 0:
            raise RuntimeError(f"Этап «{label}» завершился с кодом {code}.")

    def run(self):
        try:
            sync = self.output / "synchronized"
            landmarks = self.output / "landmarks"
            merged = self.output / "merged"
            metrics = self.output / "metrics"
            dynamics = self.output / "dynamics"
            visualization = self.output / "visualization"
            stages = [
                ("Синхронизация видеопотоков", [
                    sys.executable, "video_synchronizer.py",
                    "--input-dir", str(self.recording),
                    "--output-dir", str(sync),
                    "--reference", "cam_1", "--tolerance-ms", "1"
                ]),
                ("Детекция суставов на четырёх камерах", [
                    sys.executable, "-m", "src.detection.batch_processor",
                    "--input-dir", str(self.recording),
                    "--output-dir", str(landmarks),
                    "--model", str(self.root / "models" / "hand_landmarker.task")
                ]),
                ("Объединение результатов по синхронизированным кадрам", [
                    sys.executable, "-m", "src.detection.landmark_merger",
                    "--landmarks-dir", str(landmarks),
                    "--manifest", str(sync / "sync_manifest.csv"),
                    "--output-dir", str(merged)
                ]),
                ("Создание видео с детектированными суставами", [
                    sys.executable, "-m", "src.detection.render_annotated_videos",
                    "--video-dir", str(sync),
                    "--landmarks", str(merged / "synchronized_landmarks.csv"),
                    "--output-dir", str(visualization)
                ]),
                ("Расчёт антропометрических параметров", [
                    sys.executable, "-m", "src.analysis.hand_metrics",
                    "--input", str(merged / "synchronized_landmarks.csv"),
                    "--output", str(metrics / "hand_metrics.csv")
                ]),
                ("Расчёт динамических параметров", [
                    sys.executable, "-m", "src.analysis.hand_dynamics",
                    "--landmarks", str(merged / "synchronized_landmarks.csv"),
                    "--metrics", str(metrics / "hand_metrics.csv"),
                    "--output-dir", str(dynamics)
                ]),
            ]
            self.output.mkdir(parents=True, exist_ok=True)
            for index, (label, command) in enumerate(stages, 1):
                self.stage.emit(int((index - 1) * 100 / (len(stages) + 1)), label)
                self.run_command(command, label)
            self.stage.emit(int(len(stages) * 100 / (len(stages) + 1)), "Сохранение численных результатов в базе данных")
            from src.database.database_manager import DatabaseManager
            database_result = DatabaseManager().import_session(
                self.recording.name, self.recording, self.output
            )
            self.log.emit(
                "\\n✓ Данные зарегистрированы в SQLite: "
                f"{database_result['trajectory_count']} координатных записей, "
                f"{database_result['metric_count']} строк антропометрии, "
                f"{database_result['dynamics_count']} строк динамики."
            )
            self.stage.emit(100, "Обработка и сохранение в базе завершены")
            self.succeeded.emit(str(self.output))
        except Exception as exc:
            self.failed.emit(str(exc))


class AnalysisPage(QWidget):
    """Запуск полного конвейера обработки выбранной исходной записи."""

    def __init__(self):
        super().__init__()
        self.worker = None
        self.recordings: list[Path] = []
        root = QVBoxLayout(self)
        root.setContentsMargins(28, 24, 28, 24)
        root.setSpacing(14)

        title = QLabel("Анализ видеозаписей")
        title.setObjectName("pageTitle")
        subtitle = QLabel(
            "Выберите исходную запись. Синхронизация, детекция суставов "
            "и расчёт параметров выполняются автоматически."
        )
        subtitle.setObjectName("pageSubtitle")
        subtitle.setWordWrap(True)
        root.addWidget(title)
        root.addWidget(subtitle)

        controls = QHBoxLayout()
        controls.addWidget(QLabel("Исходная запись:"))
        self.recording_combo = QComboBox()
        self.recording_combo.setMinimumWidth(360)
        controls.addWidget(self.recording_combo, 1)
        self.refresh_button = QPushButton("Обновить список")
        self.refresh_button.clicked.connect(self.refresh_recordings)
        controls.addWidget(self.refresh_button)
        self.start_button = QPushButton("Запустить анализ")
        self.start_button.clicked.connect(self.start_analysis)
        controls.addWidget(self.start_button)
        root.addLayout(controls)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        root.addWidget(self.progress)

        log_title = QLabel("Ход обработки")
        log_title.setStyleSheet("font-weight: 600;")
        root.addWidget(log_title)
        self.log_view = QTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setStyleSheet("QTextEdit { background-color: #FFFFFF; color: #202938; selection-background-color: #315C91; selection-color: #FFFFFF; border: 1px solid #C8D2E0; border-radius: 6px; padding: 8px; font-family: Consolas, monospace; font-size: 12px; }")
        self.log_view.setPlaceholderText("Сообщения этапов обработки появятся здесь.")
        root.addWidget(self.log_view, 1)

        self.result_hint = QLabel(
            "После успешного анализа откройте раздел «Результаты» "
            "для просмотра видео с суставными ориентирами и графиков."
        )
        self.result_hint.setWordWrap(True)
        self.result_hint.setObjectName("pageSubtitle")
        root.addWidget(self.result_hint)
        self.refresh_recordings()

    def refresh_recordings(self):
        current = self.recording_combo.currentData()
        self.recordings = find_recordings()
        self.recording_combo.clear()
        for path in self.recordings:
            self.recording_combo.addItem(path.name, str(path))
        if current:
            index = self.recording_combo.findData(current)
            if index >= 0:
                self.recording_combo.setCurrentIndex(index)
        if not self.recordings:
            self.recording_combo.addItem("Исходные записи не найдены", None)

    def start_analysis(self):
        recording = self.recording_combo.currentData()
        if not recording:
            QMessageBox.information(
                self, "Нет исходной записи",
                "Сначала выполните съёмку в разделе «Сбор данных»."
            )
            return
        path = Path(recording)
        if not path.is_dir():
            QMessageBox.critical(self, "Запись не найдена", str(path))
            self.refresh_recordings()
            return
        self.log_view.clear()
        self.progress.setValue(0)
        self.start_button.setEnabled(False)
        self.refresh_button.setEnabled(False)
        self.recording_combo.setEnabled(False)
        self.worker = PipelineWorker(path)
        self.worker.log.connect(self.log_view.append)
        self.worker.stage.connect(self.on_stage)
        self.worker.succeeded.connect(self.on_success)
        self.worker.failed.connect(self.on_failure)
        self.worker.start()

    def on_stage(self, value: int, label: str):
        self.progress.setValue(value)

    def on_success(self, output: str):
        self.progress.setValue(100)
        self.log_view.append(f"\n✓ Анализ завершён. Результаты: {output}")
        self.log_view.append("✓ Все этапы обработки успешно завершены.")
        self._set_idle()

    def on_failure(self, message: str):
        self.log_view.append(f"\n✗ ОШИБКА: {message}")
        QMessageBox.critical(self, "Ошибка анализа", message)
        self._set_idle()

    def _set_idle(self):
        self.start_button.setEnabled(True)
        self.refresh_button.setEnabled(True)
        self.recording_combo.setEnabled(True)

    def shutdown(self):
        if self.worker is not None and self.worker.isRunning():
            self.worker.wait()
