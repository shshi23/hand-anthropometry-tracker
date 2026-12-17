from pathlib import Path

import cv2

from PyQt6.QtCore import Qt, QTimer, pyqtSignal, QObject
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QWidget,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QGroupBox,
    QComboBox,
    QFileDialog,
    QSpinBox,
    QMessageBox,
    QSizePolicy,
    QStackedWidget,
)

from src.capture.capture_manager import CaptureManager, CameraConfig


STATUS_COLORS = {
    "info": "#718096",
    "ok": "#16a34a",
    "error": "#dc2626",
}


def classify_status(message: str) -> str:
    """Определяет тип статуса для цветовой подсветки."""
    lowered = message.lower()
    if any(w in lowered for w in ("ошибка", "не удалось", "error", "отключена")):
        return "error"
    if any(w in lowered for w in ("подключена", "запись", "активна")):
        return "ok"
    return "info"


class CaptureSignals(QObject):
    """Безопасная передача данных из потоков захвата в GUI."""

    frame_received = pyqtSignal(str, object, int)
    status_received = pyqtSignal(str, str)


class VideoPreview(QLabel):
    """Тёмное окно предпросмотра с масштабированием без искажений."""

    double_clicked = pyqtSignal()

    def __init__(self, fixed_height: int = None, min_height: int = 160):
        super().__init__("Нет видеосигнала")
        self.setObjectName("preview")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setStyleSheet(
            "QLabel#preview {"
            "   background-color: #17191d;"
            "   color: #9ca3af;"
            "   border: 1px solid #30343b;"
            "   border-radius: 6px;"
            "}"
        )

        if fixed_height is not None:
            self.setFixedHeight(fixed_height)
            self.setSizePolicy(
                QSizePolicy.Policy.Expanding,
                QSizePolicy.Policy.Fixed,
            )
        else:
            self.setMinimumHeight(min_height)
            self.setSizePolicy(
                QSizePolicy.Policy.Expanding,
                QSizePolicy.Policy.Expanding,
            )

    def mouseDoubleClickEvent(self, event):
        self.double_clicked.emit()

    def show_frame(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        height, width, channels = rgb.shape

        image = QImage(
            rgb.data,
            width,
            height,
            channels * width,
            QImage.Format.Format_RGB888,
        ).copy()

        pixmap = QPixmap.fromImage(image).scaled(
            self.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.setPixmap(pixmap)

    def reset(self):
        self.clear()
        self.setText("Нет видеосигнала")


class CameraTile(QGroupBox):
    """Компактная карточка камеры на главной странице."""

    def __init__(self, camera_number: int):
        super().__init__(f"Камера {camera_number}")

        self.camera_id = f"cam_{camera_number}"
        self.setObjectName("cameraTile")

        self.setStyleSheet(
            "QGroupBox#cameraTile {"
            "   background-color: #ffffff;"
            "   border: 1px solid #d7dbe0;"
            "   border-radius: 8px;"
            "   margin-top: 10px;"
            "   padding: 10px;"
            "   color: #202938;"
            "   font-weight: 600;"
            "}"
            "QGroupBox#cameraTile::title {"
            "   subcontrol-origin: margin;"
            "   subcontrol-position: top left;"
            "   left: 10px;"
            "   padding: 0 6px;"
            "   background-color: #ffffff;"
            "   color: #202938;"
            "}"
            "QGroupBox#cameraTile QLabel {"
            "   background: transparent;"
            "   border: none;"
            "   color: #344256;"
            "   font-weight: 400;"
            "}"
            "QGroupBox#cameraTile QComboBox {"
            "   background-color: #ffffff;"
            "   border: 1px solid #9ca3af;"
            "   border-radius: 4px;"
            "   padding: 4px 8px;"
            "   color: #202938;"
            "}"
            "QGroupBox#cameraTile QComboBox:disabled {"
            "   background-color: #eef1f4;"
            "   color: #718096;"
            "}"
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 18, 10, 10)
        layout.setSpacing(6)

        # Маленькое превью фиксированной высоты.
        self.preview = VideoPreview(fixed_height=120)
        layout.addWidget(self.preview)

        self.device_combo = QComboBox()
        for index in range(10):
            self.device_combo.addItem(f"Камера {index}", index)
        self.device_combo.setCurrentIndex(camera_number - 1)
        layout.addWidget(self.device_combo)

        self.status_label = QLabel("Не подключена")
        layout.addWidget(self.status_label)
        self.set_status("Не подключена", "info")

    def get_config(self, width: int, height: int, fps: int) -> CameraConfig:
        return CameraConfig(
            camera_id=self.camera_id,
            device_index=self.device_combo.currentData(),
            width=width,
            height=height,
            fps=fps,
            fourcc="MJPG",
        )

    def set_status(self, message: str, kind: str = "info"):
        self.status_label.setText(message)
        self.status_label.setStyleSheet(
            f"color: {STATUS_COLORS.get(kind, '#718096')}; font-weight: 600;"
        )


class MonitorTile(QWidget):
    """Канал монитора: заголовок, крупное превью, статус, факт. FPS."""

    def __init__(self, camera_number: int):
        super().__init__()

        self.camera_id = f"cam_{camera_number}"
        self._frame_count = 0
        self._config = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        header = QHBoxLayout()
        self.title_label = QLabel(f"Камера {camera_number}")
        self.title_label.setObjectName("tileTitle")
        self.info_label = QLabel("Нет сигнала")
        self.info_label.setObjectName("tileInfo")
        header.addWidget(self.title_label)
        header.addStretch()
        header.addWidget(self.info_label)
        layout.addLayout(header)

        self.preview = VideoPreview(min_height=200)
        layout.addWidget(self.preview, 1)

        self.status_label = QLabel("Не подключена")
        self.status_label.setObjectName("tileStatus")
        layout.addWidget(self.status_label)

    def set_config(self, width: int, height: int, fps: int):
        self._config = (width, height, fps)
        self.info_label.setText(f"{width}×{height} · {fps} FPS")

    def update_frame(self, frame, timestamp_ns):
        self.preview.show_frame(frame)
        self._frame_count += 1

    def refresh_fps(self):
        """Вызывается раз в секунду: показывает фактическую частоту."""
        if self._config is None:
            self.info_label.setText("Нет сигнала")
        else:
            width, height, _ = self._config
            self.info_label.setText(
                f"{width}×{height} · {self._frame_count} FPS"
            )
        self._frame_count = 0

    def set_status(self, message: str, kind: str = "info"):
        self.status_label.setText(message)
        self.status_label.setStyleSheet(
            f"color: {STATUS_COLORS.get(kind, '#718096')}; font-weight: 600;"
        )

    def reset(self):
        self.preview.reset()
        self._frame_count = 0
        self.set_status("Не подключена", "info")


class CameraMonitorWindow(QWidget):
    """Отдельное окно мониторинга: сетка 2×2, solo по двойному щелчку."""

    def __init__(self, signals: CaptureSignals, parent=None):
        super().__init__(parent, Qt.WindowType.Window)

        self.setWindowTitle("Монитор камер")
        self.resize(1280, 800)
        self.setObjectName("monitorRoot")
        self.setStyleSheet(
            "QWidget#monitorRoot { background-color: #101318; }"
            "QWidget#monitorRoot QLabel {"
            "   color: #d1d5db; background: transparent;"
            "}"
            "QWidget#monitorRoot QLabel#tileTitle {"
            "   color: #ffffff; font-weight: 600; font-size: 14px;"
            "}"
            "QWidget#monitorRoot QPushButton {"
            "   background-color: #232a33; color: #e5e7eb;"
            "   border: 1px solid #3a424d; border-radius: 6px;"
            "   padding: 6px 14px;"
            "}"
            "QWidget#monitorRoot QPushButton:hover {"
            "   background-color: #2c3540;"
            "}"
        )

        self.tiles = {}
        self.solo_id = None

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)

        # Шапка монитора.
        header = QHBoxLayout()
        title = QLabel("Монитор камер")
        title.setStyleSheet(
            "color: #ffffff; font-size: 20px; font-weight: 600;"
        )
        hint = QLabel(
            "Двойной щелчок по камере — увеличить; повторный — сетка 2×2."
        )
        hint.setStyleSheet("color: #718096;")

        self.grid_button = QPushButton("Все камеры (2×2)")
        self.grid_button.clicked.connect(self.show_grid)

        self.fullscreen_button = QPushButton("Полный экран")
        self.fullscreen_button.clicked.connect(self.toggle_fullscreen)

        header.addWidget(title)
        header.addWidget(hint)
        header.addStretch()
        header.addWidget(self.grid_button)
        header.addWidget(self.fullscreen_button)
        root.addLayout(header)

        # Две страницы: сетка и одиночный канал.
        self.stack = QStackedWidget()

        self.grid_page = QWidget()
        self.grid = QGridLayout(self.grid_page)
        self.grid.setSpacing(10)
        self.grid.setColumnStretch(0, 1)
        self.grid.setColumnStretch(1, 1)
        self.grid.setRowStretch(0, 1)
        self.grid.setRowStretch(1, 1)

        self.solo_page = QWidget()
        self.solo_layout = QVBoxLayout(self.solo_page)
        self.solo_layout.setContentsMargins(0, 0, 0, 0)

        self.stack.addWidget(self.grid_page)
        self.stack.addWidget(self.solo_page)
        root.addWidget(self.stack, 1)

        for number in range(1, 5):
            tile = MonitorTile(number)
            self.tiles[tile.camera_id] = tile
            self.grid.addWidget(tile, (number - 1) // 2, (number - 1) % 2)

            tile.preview.double_clicked.connect(
                lambda cid=tile.camera_id: self.toggle_solo(cid)
            )

        # Подписка на кадры и статусы уже работающего менеджера.
        signals.frame_received.connect(self.on_frame)
        signals.status_received.connect(self.on_status)

        self.fps_timer = QTimer(self)
        self.fps_timer.timeout.connect(self.refresh_fps)
        self.fps_timer.start(1000)

    def apply_settings(self, width: int, height: int, fps: int):
        for tile in self.tiles.values():
            tile.set_config(width, height, fps)

    def on_frame(self, camera_id, frame, timestamp_ns):
        if not self.isVisible():
            return
        tile = self.tiles.get(camera_id)
        if tile:
            tile.update_frame(frame, timestamp_ns)

    def on_status(self, camera_id, message):
        if camera_id == "all":
            return
        tile = self.tiles.get(camera_id)
        if tile:
            tile.set_status(message, classify_status(message))

    def toggle_solo(self, camera_id: str):
        if self.solo_id == camera_id:
            self.show_grid()
        else:
            self.show_solo(camera_id)

    def show_solo(self, camera_id: str):
        if self.solo_id is not None:
            self.show_grid()
        tile = self.tiles[camera_id]
        self.solo_layout.addWidget(tile)
        self.solo_id = camera_id
        self.stack.setCurrentWidget(self.solo_page)

    def show_grid(self):
        for index, tile in enumerate(self.tiles.values()):
            self.grid.addWidget(tile, index // 2, index % 2)
        self.solo_id = None
        self.stack.setCurrentWidget(self.grid_page)

    def toggle_fullscreen(self):
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    def refresh_fps(self):
        for tile in self.tiles.values():
            tile.refresh_fps()

    def reset_views(self):
        for tile in self.tiles.values():
            tile.reset()


class CapturePage(QWidget):
    """Главная страница управления установкой и записью."""

    def __init__(self):
        super().__init__()

        self.manager = None
        self.monitor_window = None

        self.signals = CaptureSignals()
        self.signals.frame_received.connect(self.update_preview)
        self.signals.status_received.connect(self.update_status)

        self.camera_tiles = {}
        self.output_dir = (Path("data") / "recordings").resolve()
        self.is_connected = False
        self.is_recording = False
        self.elapsed_seconds = 0

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_recording_timer)

        self.init_ui()

    def init_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(22, 18, 22, 18)
        main_layout.setSpacing(12)

        title = QLabel("Сбор видеоданных")
        title.setStyleSheet(
            "font-size: 24px; font-weight: 600; color: #202938;"
        )
        subtitle = QLabel(
            "Управление подключением и записью. "
            "Крупный просмотр — в отдельном мониторе камер."
        )
        subtitle.setStyleSheet("color: #718096;")
        main_layout.addWidget(title)
        main_layout.addWidget(subtitle)

        #Compactные карточки камер в один ряд.
        preview_header = QHBoxLayout()
        preview_title = QLabel("Предпросмотр камер")
        preview_title.setStyleSheet(
            "color: #202938; font-weight: 600;"
        )
        self.monitor_button = QPushButton("Открыть монитор камер")
        self.monitor_button.clicked.connect(self.open_monitor)
        preview_header.addWidget(preview_title)
        preview_header.addStretch()
        preview_header.addWidget(self.monitor_button)
        main_layout.addLayout(preview_header)

        tiles_layout = QHBoxLayout()
        tiles_layout.setSpacing(12)
        for number in range(1, 5):
            tile = CameraTile(number)
            self.camera_tiles[tile.camera_id] = tile
            tiles_layout.addWidget(tile, 1)
        main_layout.addLayout(tiles_layout)

        # Общие параметры захвата.
        camera_settings_group = QGroupBox("Общие параметры захвата")
        camera_settings_layout = QHBoxLayout(camera_settings_group)
        camera_settings_layout.setContentsMargins(12, 10, 12, 10)
        camera_settings_layout.setSpacing(8)

        resolution_label = QLabel("Разрешение:")
        resolution_label.setStyleSheet("color: #344256;")
        camera_settings_layout.addWidget(resolution_label)

        self.resolution_combo = QComboBox()
        self.resolution_combo.addItems([
            "640x480",
            "800x600",
            "1280x720",
            "1280x800",
            "1920x1080",
        ])
        self.resolution_combo.setCurrentText("640x480")
        self.resolution_combo.setMinimumWidth(130)
        self.resolution_combo.currentIndexChanged.connect(
            self.on_settings_changed
        )
        camera_settings_layout.addWidget(self.resolution_combo)

        fps_label = QLabel("Частота кадров:")
        fps_label.setStyleSheet("color: #344256;")
        camera_settings_layout.addWidget(fps_label)

        self.fps_combo = QComboBox()
        self.fps_combo.addItems(["15", "30", "60", "120"])
        self.fps_combo.setCurrentText("30")
        self.fps_combo.setMinimumWidth(90)
        self.fps_combo.currentIndexChanged.connect(self.on_settings_changed)
        camera_settings_layout.addWidget(self.fps_combo)
        camera_settings_layout.addStretch()

        main_layout.addWidget(camera_settings_group)

        # Параметры записи.
        recording_group = QGroupBox("Параметры записи")
        recording_layout = QVBoxLayout(recording_group)
        recording_layout.setContentsMargins(12, 10, 12, 10)
        recording_layout.setSpacing(8)

        mode_layout = QHBoxLayout()
        mode_label = QLabel("Режим записи:")
        mode_label.setStyleSheet("color: #344256;")
        mode_layout.addWidget(mode_label)

        self.mode_combo = QComboBox()
        self.mode_combo.addItems([
            "Ручная остановка",
            "По заданной длительности",
        ])
        self.mode_combo.setMinimumWidth(220)
        mode_layout.addWidget(self.mode_combo)
        mode_layout.addStretch()
        recording_layout.addLayout(mode_layout)

        duration_layout = QHBoxLayout()
        duration_label = QLabel("Длительность (сек.):")
        duration_label.setStyleSheet("color: #344256;")
        duration_layout.addWidget(duration_label)

        self.duration_spin = QSpinBox()
        self.duration_spin.setRange(1, 3600)
        self.duration_spin.setValue(30)
        self.duration_spin.setSuffix(" с")
        self.duration_spin.setStyleSheet("""
            QSpinBox { color: #202938; }
            QSpinBox::up-button, QSpinBox::down-button {
                background-color: #FFFFFF;
                border: 1px solid #C8D2E0;
                width: 18px;
            }
            QSpinBox::up-arrow {
                width: 0px; height: 0px;
                border-left: 5px solid transparent;
                border-right: 5px solid transparent;
                border-bottom: 6px solid #26364A;
            }
            QSpinBox::down-arrow {
                width: 0px; height: 0px;
                border-left: 5px solid transparent;
                border-right: 5px solid transparent;
                border-top: 6px solid #26364A;
            }
        """)
        duration_layout.addWidget(self.duration_spin)
        duration_layout.addStretch()
        recording_layout.addLayout(duration_layout)

        folder_layout = QHBoxLayout()
        self.folder_label = QLabel(str(self.output_dir))
        self.folder_label.setWordWrap(True)
        self.folder_label.setStyleSheet("color: #344256;")

        self.folder_button = QPushButton("Выбрать папку")
        self.folder_button.clicked.connect(self.select_output_folder)
        folder_layout.addWidget(self.folder_label, 1)
        folder_layout.addWidget(self.folder_button)
        recording_layout.addLayout(folder_layout)

        main_layout.addWidget(recording_group)

        # Таймер и кнопки управления.
        self.timer_label = QLabel("00:00")
        self.timer_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.timer_label.setStyleSheet(
            "color: #202938; font-size: 26px; font-weight: 600;"
        )
        main_layout.addWidget(self.timer_label)

        buttons_layout = QHBoxLayout()
        self.connect_button = QPushButton("Подключить камеры")
        self.connect_button.clicked.connect(self.connect_cameras)

        self.start_button = QPushButton("Начать запись")
        self.start_button.setEnabled(False)
        self.start_button.clicked.connect(self.start_recording)

        self.stop_button = QPushButton("Остановить запись")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop_recording)

        self.disconnect_button = QPushButton("Отключить камеры")
        self.disconnect_button.setEnabled(False)
        self.disconnect_button.clicked.connect(self.disconnect_cameras)

        buttons_layout.addWidget(self.connect_button)
        buttons_layout.addWidget(self.start_button)
        buttons_layout.addWidget(self.stop_button)
        buttons_layout.addWidget(self.disconnect_button)
        main_layout.addLayout(buttons_layout)

        self.general_status = QLabel("Камеры не подключены.")
        self.general_status.setStyleSheet(
            "color: #315C91; font-weight: 600;"
        )
        main_layout.addWidget(self.general_status)
        main_layout.addStretch(1)

    # ---------- Монитор ----------

    def open_monitor(self):
        """Открывает (или поднимает) окно монитора без перезапуска камер."""
        if self.monitor_window is None:
            self.monitor_window = CameraMonitorWindow(self.signals, self)
            self.monitor_window.apply_settings(*self.current_capture_params())

        self.monitor_window.show()
        self.monitor_window.raise_()
        self.monitor_window.activateWindow()

    def current_capture_params(self):
        width, height = map(
            int, self.resolution_combo.currentText().split("x")
        )
        return width, height, int(self.fps_combo.currentText())

    def on_settings_changed(self):
        if self.monitor_window is not None and not self.is_connected:
            self.monitor_window.apply_settings(*self.current_capture_params())

    # ---------- Настройки и подключение ----------

    def select_output_folder(self):
        folder = QFileDialog.getExistingDirectory(
            self,
            "Выберите папку для сохранения записей",
            str(self.output_dir),
        )
        if folder:
            self.output_dir = Path(folder)
            self.folder_label.setText(folder)

    def connect_cameras(self):
        width, height, fps = self.current_capture_params()

        configs = [
            tile.get_config(width, height, fps)
            for tile in self.camera_tiles.values()
        ]

        indices = [config.device_index for config in configs]
        if len(indices) != len(set(indices)):
            QMessageBox.warning(
                self,
                "Ошибка настройки",
                "Для каждой панели необходимо выбрать "
                "отдельное устройство.",
            )
            return

        self.manager = CaptureManager(
            frame_callback=self.on_frame_received,
            status_callback=self.on_status_received,
        )

        try:
            self.manager.start_cameras(configs)
        except Exception as error:
            self.manager = None
            QMessageBox.critical(self, "Ошибка подключения", str(error))
            return

        self.is_connected = True
        self.connect_button.setEnabled(False)
        self.disconnect_button.setEnabled(True)
        self.start_button.setEnabled(True)

        for tile in self.camera_tiles.values():
            tile.device_combo.setEnabled(False)
        self.resolution_combo.setEnabled(False)
        self.fps_combo.setEnabled(False)

        if self.monitor_window is not None:
            self.monitor_window.apply_settings(width, height, fps)

        self.general_status.setText("Выполняется подключение камер...")

    # ---------- Приём данных из потоков ----------

    def on_frame_received(self, camera_id, frame, timestamp_ns):
        self.signals.frame_received.emit(camera_id, frame, timestamp_ns)

    def on_status_received(self, camera_id, message):
        self.signals.status_received.emit(camera_id, message)

    def update_preview(self, camera_id, frame, timestamp_ns):
        tile = self.camera_tiles.get(camera_id)
        if tile:
            tile.preview.show_frame(frame)

    def update_status(self, camera_id, message):
        if camera_id == "all":
            self.general_status.setText(message)
            return

        tile = self.camera_tiles.get(camera_id)
        if tile:
            tile.set_status(message, classify_status(message))

        self.general_status.setText(f"{camera_id}: {message}")

    # ---------- Запись ----------

    def start_recording(self):
        if self.manager is None or self.is_recording:
            return

        output_dir = self.output_dir / datetime_now_folder()

        duration = None
        if self.mode_combo.currentIndex() == 1:
            duration = self.duration_spin.value()

        try:
            self.manager.start_recording(
                output_dir=output_dir,
                duration_s=duration,
            )
        except Exception as error:
            QMessageBox.critical(self, "Ошибка записи", str(error))
            return

        self.is_recording = True
        self.elapsed_seconds = 0
        self.timer_label.setText("00:00")
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.timer.start(1000)

    def stop_recording(self):
        if self.manager is None:
            return

        self.manager.stop_recording()
        self.is_recording = False
        self.timer.stop()
        self.start_button.setEnabled(self.is_connected)
        self.stop_button.setEnabled(False)
        self.general_status.setText("Запись остановлена.")

    def update_recording_timer(self):
        if not self.is_recording:
            return

        self.elapsed_seconds += 1
        minutes = self.elapsed_seconds // 60
        seconds = self.elapsed_seconds % 60
        self.timer_label.setText(f"{minutes:02d}:{seconds:02d}")

        if (
            self.mode_combo.currentIndex() == 1
            and self.elapsed_seconds >= self.duration_spin.value()
        ):
            self.manager.stop_recording()
            self.is_recording = False
            self.timer.stop()
            self.stop_button.setEnabled(False)
            self.start_button.setEnabled(True)
            self.general_status.setText(
                "Запись завершена по заданной длительности."
            )

    # ---------- Отключение ----------

    def disconnect_cameras(self):
        if self.manager is not None:
            self.manager.stop_cameras()
            self.manager = None

        self.timer.stop()
        self.is_connected = False
        self.is_recording = False

        self.connect_button.setEnabled(True)
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(False)
        self.disconnect_button.setEnabled(False)

        for tile in self.camera_tiles.values():
            tile.device_combo.setEnabled(True)
            tile.preview.reset()
            tile.set_status("Не подключена", "info")

        if self.monitor_window is not None:
            self.monitor_window.reset_views()

        self.resolution_combo.setEnabled(True)
        self.fps_combo.setEnabled(True)
        self.timer_label.setText("00:00")
        self.general_status.setText("Камеры отключены.")

    def shutdown(self):
        """Вызывается при закрытии главного окна."""
        if self.monitor_window is not None:
            self.monitor_window.close()
            self.monitor_window = None
        self.disconnect_cameras()


def datetime_now_folder():
    """Формирует имя каталога текущей записи."""
    from datetime import datetime
    return datetime.now().strftime("recording_%Y%m%d_%H%M%S")