from pathlib import Path
import math

import cv2
import pandas as pd

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QImage, QPixmap, QPainter, QPen
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QFileDialog, QComboBox, QSlider, QSplitter, QTableWidget,
    QTableWidgetItem, QGroupBox, QGridLayout, QMessageBox,
    QSizePolicy
)


class PlaceholderPage(QWidget):
    def __init__(self, title: str, description: str):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(30, 25, 30, 25)
        layout.setSpacing(15)
        title_label = QLabel(title)
        title_label.setObjectName("pageTitle")
        description_label = QLabel(description)
        description_label.setObjectName("pageSubtitle")
        description_label.setWordWrap(True)
        status_label = QLabel("Модуль находится в разработке")
        status_label.setObjectName("statusLabel")
        layout.addWidget(title_label)
        layout.addWidget(description_label)
        layout.addWidget(status_label)
        layout.addStretch()


class TrendPlot(QWidget):
    """Небольшой график временного ряда без дополнительной Qt-зависимости."""

    def __init__(self, title, y_label):
        super().__init__()
        self.title = title
        self.y_label = y_label
        self.x = []
        self.y = []
        self.cursor_x = None
        self.setMinimumHeight(145)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_series(self, x, y, cursor_x=None):
        self.x = list(x)
        self.y = list(y)
        self.cursor_x = cursor_x
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self.rect().adjusted(48, 27, -12, -25)
        painter.setPen(QPen(Qt.GlobalColor.darkGray, 1))
        painter.drawText(8, 18, self.title)
        painter.drawRect(rect)
        painter.drawText(5, rect.center().y(), self.y_label)

        valid = [(float(x), float(y)) for x, y in zip(self.x, self.y)
                 if math.isfinite(float(x)) and math.isfinite(float(y))]
        if len(valid) < 2:
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, "Нет данных для графика")
            return

        xs = [p[0] for p in valid]
        ys = [p[1] for p in valid]
        xmin, xmax = min(xs), max(xs)
        ymin, ymax = min(ys), max(ys)
        if xmax <= xmin:
            xmax = xmin + 1.0
        if ymax <= ymin:
            ymax = ymin + 1.0
        pad = (ymax - ymin) * 0.08
        ymin -= pad
        ymax += pad

        def point(x, y):
            px = rect.left() + (x - xmin) / (xmax - xmin) * rect.width()
            py = rect.bottom() - (y - ymin) / (ymax - ymin) * rect.height()
            return int(px), int(py)

        painter.setPen(QPen(Qt.GlobalColor.lightGray, 1, Qt.PenStyle.DotLine))
        for fraction in (0.25, 0.5, 0.75):
            yy = int(rect.top() + fraction * rect.height())
            painter.drawLine(rect.left(), yy, rect.right(), yy)

        painter.setPen(QPen(Qt.GlobalColor.darkBlue, 2))
        previous = None
        for x, y in valid:
            current = point(x, y)
            if previous is not None:
                painter.drawLine(previous[0], previous[1], current[0], current[1])
            previous = current

        if self.cursor_x is not None and xmin <= self.cursor_x <= xmax:
            cx, _ = point(self.cursor_x, ymin)
            painter.setPen(QPen(Qt.GlobalColor.red, 1, Qt.PenStyle.DashLine))
            painter.drawLine(cx, rect.top(), cx, rect.bottom())

        painter.setPen(QPen(Qt.GlobalColor.darkGray, 1))
        painter.drawText(rect.left(), rect.bottom() + 18, f"{xmin:.2f} s")
        painter.drawText(rect.right() - 55, rect.bottom() + 18, f"{xmax:.2f} s")


class AnalysisPage(QWidget):
    """Просмотр уже рассчитанных результатов одной многокамерной записи."""

    CONNECTIONS = [
        (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
        (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14),
        (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)
    ]

    def __init__(self):
        super().__init__()
        self.root_dir = None
        self.cap = None
        self.frame_count = 0
        self.current_frame = 0
        self.landmarks = pd.DataFrame()
        self.metrics = pd.DataFrame()
        self.velocities = pd.DataFrame()
        self.angular = pd.DataFrame()
        self.summary = pd.DataFrame()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.next_frame)
        self._build_ui()

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(12)

        header = QHBoxLayout()
        titles = QVBoxLayout()
        title = QLabel("Анализ видеозаписей")
        title.setObjectName("pageTitle")
        subtitle = QLabel("Просмотр ориентиров, антропометрических и динамических параметров")
        subtitle.setObjectName("pageSubtitle")
        titles.addWidget(title)
        titles.addWidget(subtitle)
        header.addLayout(titles)
        header.addStretch()
        self.load_button = QPushButton("Открыть результаты записи")
        self.load_button.clicked.connect(self.choose_recording)
        header.addWidget(self.load_button)
        root.addLayout(header)

        selectors = QHBoxLayout()
        selectors.addWidget(QLabel("Камера:"))
        self.camera_combo = QComboBox()
        self.camera_combo.addItems(["cam_1", "cam_2", "cam_3", "cam_4"])
        self.camera_combo.currentTextChanged.connect(self.camera_changed)
        selectors.addWidget(self.camera_combo)
        selectors.addSpacing(20)
        selectors.addWidget(QLabel("Ориентир:"))
        self.landmark_combo = QComboBox()
        self.landmark_combo.addItems([str(i) for i in range(21)])
        self.landmark_combo.setCurrentText("8")
        self.landmark_combo.currentTextChanged.connect(self.refresh_plots)
        selectors.addWidget(self.landmark_combo)
        selectors.addSpacing(20)
        selectors.addWidget(QLabel("Сустав:"))
        self.angle_combo = QComboBox()
        self.angle_combo.currentTextChanged.connect(self.refresh_plots)
        selectors.addWidget(self.angle_combo, 1)
        root.addLayout(selectors)

        split = QSplitter(Qt.Orientation.Horizontal)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        self.video_label = QLabel("Загрузите папку с результатами обработки")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setMinimumSize(420, 280)
        self.video_label.setStyleSheet("background:#17191d;color:#cbd5e1;border-radius:6px;")
        left_layout.addWidget(self.video_label, 1)

        playback = QHBoxLayout()
        self.play_button = QPushButton("Воспроизвести")
        self.play_button.setEnabled(False)
        self.play_button.clicked.connect(self.toggle_playback)
        self.frame_slider = QSlider(Qt.Orientation.Horizontal)
        self.frame_slider.setRange(0, 0)
        self.frame_slider.setEnabled(False)
        self.frame_slider.valueChanged.connect(self.show_frame)
        self.frame_label = QLabel("Кадр —")
        playback.addWidget(self.play_button)
        playback.addWidget(self.frame_slider, 1)
        playback.addWidget(self.frame_label)
        left_layout.addLayout(playback)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        self.status_label = QLabel("Результаты не загружены")
        self.status_label.setObjectName("statusLabel")
        right_layout.addWidget(self.status_label)

        self.metrics_table = QTableWidget(0, 2)
        self.metrics_table.setHorizontalHeaderLabels(["Параметр", "Значение"])
        self.metrics_table.horizontalHeader().setStretchLastSection(True)
        self.metrics_table.setMinimumHeight(210)
        right_layout.addWidget(self.metrics_table)

        self.speed_plot = TrendPlot("Скорость выбранного ориентира", "px/s")
        self.angle_plot = TrendPlot("Угол выбранного сустава", "град")
        self.angular_plot = TrendPlot("Угловая скорость сустава", "град/с")
        right_layout.addWidget(self.speed_plot, 1)
        right_layout.addWidget(self.angle_plot, 1)
        right_layout.addWidget(self.angular_plot, 1)

        split.addWidget(left)
        split.addWidget(right)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        root.addWidget(split, 1)

    def choose_recording(self):
        directory = QFileDialog.getExistingDirectory(
            self, "Выберите папку обработанной записи", "data/processed"
        )
        if directory:
            self.load_recording(Path(directory))

    def _resolve_files(self, root):
        # Ожидаем структуру recording_001/{synchronized,merged,metrics,dynamics}.
        sync_dir = root / "synchronized"
        merged_dir = root / "merged"
        metrics_dir = root / "metrics"
        dynamics_dir = root / "dynamics"
        candidates = {
            "landmarks": merged_dir / "synchronized_landmarks.csv",
            "metrics": metrics_dir / "hand_metrics.csv",
            "velocities": dynamics_dir / "landmark_velocities.csv",
            "angular": dynamics_dir / "joint_angular_velocities.csv",
            "summary": dynamics_dir / "hand_dynamics_summary.csv",
        }
        return sync_dir, candidates

    def load_recording(self, root: Path):
        sync_dir, files = self._resolve_files(root)
        missing = [str(p) for p in files.values() if not p.is_file()]
        if missing:
            QMessageBox.critical(
                self, "Не найдены результаты",
                "В выбранной папке отсутствуют файлы:\n" + "\n".join(missing)
            )
            return

        camera = self.camera_combo.currentText()
        video_path = sync_dir / f"{camera}_synced.avi"
        if not video_path.is_file():
            video_path = sync_dir / f"{camera}_synced.mp4"
        if not video_path.is_file():
            QMessageBox.warning(
                self, "Видео не найдено",
                f"Не найден синхронизированный файл {camera}_synced.avi/.mp4. "
                "Проверьте, что синхронизатор запускался без --no-video."
            )
            return

        try:
            new_data = {name: pd.read_csv(path) for name, path in files.items()}
            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                raise RuntimeError(f"Не удалось открыть видео: {video_path}")
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if count <= 0:
                cap.release()
                raise RuntimeError("Видеофайл не содержит доступных кадров.")
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка загрузки", str(exc))
            return

        self._release_video()
        self.root_dir = root
        self.landmarks = new_data["landmarks"]
        self.metrics = new_data["metrics"]
        self.velocities = new_data["velocities"]
        self.angular = new_data["angular"]
        self.summary = new_data["summary"]
        self.cap = cap
        self.frame_count = count
        self.current_frame = 0

        angle_columns = [
            c for c in self.metrics.columns
            if c.endswith("_flexion_deg")
        ]
        self.angle_combo.blockSignals(True)
        self.angle_combo.clear()
        self.angle_combo.addItems(angle_columns)
        self.angle_combo.blockSignals(False)

        self.frame_slider.blockSignals(True)
        self.frame_slider.setRange(0, count - 1)
        self.frame_slider.setValue(0)
        self.frame_slider.setEnabled(True)
        self.frame_slider.blockSignals(False)
        self.play_button.setEnabled(True)
        self.status_label.setText(
            f"Загружено: {root.name} · {camera} · {count} кадров"
        )
        self.show_frame(0)

    def camera_changed(self, camera):
        if self.root_dir is not None:
            self.load_recording(self.root_dir)

    def _release_video(self):
        self.timer.stop()
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.play_button.setText("Воспроизвести")

    def toggle_playback(self):
        if self.cap is None:
            return
        if self.timer.isActive():
            self.timer.stop()
            self.play_button.setText("Воспроизвести")
        else:
            self.timer.start(33)
            self.play_button.setText("Пауза")

    def next_frame(self):
        if self.current_frame + 1 >= self.frame_count:
            self.timer.stop()
            self.play_button.setText("Воспроизвести")
            return
        self.frame_slider.setValue(self.current_frame + 1)

    def show_frame(self, index):
        if self.cap is None:
            return
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = self.cap.read()
        if not ok:
            return
        self.current_frame = int(index)
        camera = self.camera_combo.currentText()
        rows = self.landmarks[
            (self.landmarks["camera"] == camera)
            & (self.landmarks["sync_index"] == self.current_frame)
        ]
        points = {}
        for _, row in rows.iterrows():
            if pd.notna(row.get("x_px")) and pd.notna(row.get("y_px")):
                points[int(row["landmark_id"])] = (
                    int(round(float(row["x_px"]))),
                    int(round(float(row["y_px"])))
                )
        for a, b in self.CONNECTIONS:
            if a in points and b in points:
                cv2.line(frame, points[a], points[b], (60, 220, 100), 2)
        for point in points.values():
            cv2.circle(frame, point, 4, (30, 80, 255), -1)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        image = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
        self.video_label.setPixmap(QPixmap.fromImage(image).scaled(
            self.video_label.size(), Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        ))
        self.frame_label.setText(f"Кадр {self.current_frame + 1}/{self.frame_count}")
        self._update_metrics_table(camera)
        self.refresh_plots()

    def _update_metrics_table(self, camera):
        row = self.metrics[
            (self.metrics["camera"] == camera)
            & (self.metrics["sync_index"] == self.current_frame)
        ]
        self.metrics_table.setRowCount(0)
        if row.empty:
            return
        record = row.iloc[0]
        columns = [
            ("Ширина ладони", "palm_width_px", "px"),
            ("Длина ладони", "palm_length_px", "px"),
            ("Большой палец", "thumb_length_px", "px"),
            ("Указательный палец", "index_length_px", "px"),
            ("Средний палец", "middle_length_px", "px"),
            ("Безымянный палец", "ring_length_px", "px"),
            ("Мизинец", "little_length_px", "px"),
        ]
        for label, column, unit in columns:
            value = record.get(column, float("nan"))
            if pd.notna(value):
                self._add_metric(label, f"{float(value):.2f} {unit}")
        angle = self.angle_combo.currentText()
        if angle and angle in record and pd.notna(record[angle]):
            self._add_metric(angle, f"{float(record[angle]):.2f}°")

    def _add_metric(self, name, value):
        row = self.metrics_table.rowCount()
        self.metrics_table.insertRow(row)
        self.metrics_table.setItem(row, 0, QTableWidgetItem(name))
        self.metrics_table.setItem(row, 1, QTableWidgetItem(value))

    def refresh_plots(self):
        if self.root_dir is None or self.metrics.empty:
            return
        camera = self.camera_combo.currentText()
        frame = self.current_frame
        landmark_id = int(self.landmark_combo.currentText())
        angle = self.angle_combo.currentText()

        def time_seconds(data):
            if "camera_cfr_ns" in data.columns:
                t = pd.to_numeric(data["camera_cfr_ns"], errors="coerce")
            elif "session_slot" in data.columns:
                t = pd.to_numeric(data["session_slot"], errors="coerce") * (1e9 / 60.0)
            else:
                t = pd.to_numeric(data["sync_index"], errors="coerce") * (1e9 / 60.0)
            return (t - t.min()) / 1e9

        velocity = self.velocities[
            (self.velocities["camera"] == camera)
            & (self.velocities["landmark_id"] == landmark_id)
        ].sort_values("sync_index")
        if not velocity.empty:
            t = time_seconds(velocity)
            current = velocity[velocity["sync_index"] == frame]
            cursor = float(time_seconds(current).iloc[0]) if not current.empty else None
            self.speed_plot.set_series(t, velocity["speed_px_s"], cursor)
        else:
            self.speed_plot.set_series([], [])

        metric = self.metrics[self.metrics["camera"] == camera].sort_values("sync_index")
        if angle and angle in metric.columns and not metric.empty:
            t = time_seconds(metric)
            current = metric[metric["sync_index"] == frame]
            cursor = float(time_seconds(current).iloc[0]) if not current.empty else None
            self.angle_plot.set_series(t, metric[angle], cursor)
        else:
            self.angle_plot.set_series([], [])

        angular = self.angular[
            (self.angular["camera"] == camera)
            & (self.angular["joint_angle"] == angle)
        ].sort_values("sync_index")
        if not angular.empty:
            t = time_seconds(angular)
            current = angular[angular["sync_index"] == frame]
            cursor = float(time_seconds(current).iloc[0]) if not current.empty else None
            self.angular_plot.set_series(t, angular["angular_velocity_deg_s"], cursor)
        else:
            self.angular_plot.set_series([], [])

    def shutdown(self):
        self._release_video()
