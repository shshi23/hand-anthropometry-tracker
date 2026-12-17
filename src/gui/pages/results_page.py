from __future__ import annotations

import math
from pathlib import Path

import cv2
import pandas as pd
from PyQt6.QtCore import Qt, QTimer, QElapsedTimer
from PyQt6.QtGui import QImage, QPixmap, QPainter, QPen
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QComboBox,
    QSlider, QSplitter, QTableWidget, QTableWidgetItem, QMessageBox,
    QGridLayout, QSizePolicy
)

from src.gui.pages.analysis_page import project_root, find_recordings


CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14),
    (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)
]


class TrendPlot(QWidget):
    def __init__(self, title: str, unit: str):
        super().__init__()
        self.title, self.unit = title, unit
        self.x, self.y, self.cursor_x = [], [], None
        self.setMinimumHeight(145)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_series(self, x, y, cursor_x=None):
        self.x, self.y, self.cursor_x = list(x), list(y), cursor_x
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = self.rect().adjusted(52, 27, -12, -24)
        p.setPen(QPen(Qt.GlobalColor.darkGray, 1))
        p.drawText(8, 18, self.title)
        p.drawRect(r)
        valid = []
        for x, y in zip(self.x, self.y):
            try:
                x, y = float(x), float(y)
                if math.isfinite(x) and math.isfinite(y):
                    valid.append((x, y))
            except (TypeError, ValueError):
                continue
        if len(valid) < 2:
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, "Недостаточно данных")
            return
        xs, ys = [v[0] for v in valid], [v[1] for v in valid]
        xmin, xmax = min(xs), max(xs)
        ymin, ymax = min(ys), max(ys)
        if xmax == xmin: xmax = xmin + 1
        if ymax == ymin: ymax = ymin + 1
        margin = (ymax - ymin) * .08
        ymin, ymax = ymin - margin, ymax + margin
        def xy(x, y):
            return (int(r.left() + (x-xmin)/(xmax-xmin)*r.width()),
                    int(r.bottom() - (y-ymin)/(ymax-ymin)*r.height()))
        p.setPen(QPen(Qt.GlobalColor.lightGray, 1, Qt.PenStyle.DotLine))
        for f in (.25, .5, .75):
            yy = int(r.top() + f*r.height())
            p.drawLine(r.left(), yy, r.right(), yy)
        p.setPen(QPen(Qt.GlobalColor.darkBlue, 2))
        prev = None
        for x, y in valid:
            cur = xy(x, y)
            if prev is not None: p.drawLine(*prev, *cur)
            prev = cur
        if self.cursor_x is not None and xmin <= self.cursor_x <= xmax:
            cx, _ = xy(self.cursor_x, ymin)
            p.setPen(QPen(Qt.GlobalColor.red, 1, Qt.PenStyle.DashLine))
            p.drawLine(cx, r.top(), cx, r.bottom())
        p.setPen(QPen(Qt.GlobalColor.darkGray, 1))
        p.drawText(r.left(), r.bottom()+17, f"{xmin:.2f} с")
        p.drawText(r.right()-55, r.bottom()+17, f"{xmax:.2f} с")


class ResultsPage(QWidget):
    """Просмотр видео с суставными ориентирами и рассчитанных временных рядов."""

    def __init__(self):
        super().__init__()
        self.root_dir = None
        self.caps = {}
        self.decoder_next_index = {}
        self.frame_count = 0
        self.fps = 60.0
        self.play_clock = QElapsedTimer()
        self.play_start_frame = 0
        self.landmark_lookup = {}
        self.current_frame = 0
        self.landmarks = pd.DataFrame()
        self.metrics = pd.DataFrame()
        self.velocities = pd.DataFrame()
        self.angular = pd.DataFrame()
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.timeout.connect(self.next_frame)
        self.playback_interval_ms = 5
        self._build_ui()
        self.refresh_sessions()

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(10)
        title = QLabel("Результаты анализа")
        title.setObjectName("pageTitle")
        subtitle = QLabel("Просмотр синхронизированных видеозаписей, суставных ориентиров и динамики параметров")
        subtitle.setObjectName("pageSubtitle")
        root.addWidget(title)
        root.addWidget(subtitle)

        selectors = QHBoxLayout()
        selectors.addWidget(QLabel("Сессия:"))
        self.session_combo = QComboBox()
        self.session_combo.setMinimumWidth(180)
        self.session_combo.currentIndexChanged.connect(self.session_changed)
        selectors.addWidget(self.session_combo)
        refresh = QPushButton("Обновить")
        refresh.clicked.connect(self.refresh_sessions)
        selectors.addWidget(refresh)
        selectors.addSpacing(12)
        selectors.addWidget(QLabel("Камера:"))
        self.camera_combo = QComboBox()
        self.camera_combo.addItems([f"cam_{i}" for i in range(1, 5)])
        self.camera_combo.currentTextChanged.connect(self.refresh_selected_camera)
        selectors.addWidget(self.camera_combo)
        selectors.addSpacing(12)
        selectors.addWidget(QLabel("Ориентир:"))
        self.landmark_combo = QComboBox()
        self.landmark_combo.addItems([str(i) for i in range(21)])
        self.landmark_combo.setCurrentText("8")
        self.landmark_combo.currentTextChanged.connect(self.refresh_plots)
        selectors.addWidget(self.landmark_combo)
        selectors.addSpacing(12)
        selectors.addWidget(QLabel("Сустав:"))
        self.angle_combo = QComboBox()
        self.angle_combo.currentTextChanged.connect(self.refresh_plots)
        selectors.addWidget(self.angle_combo, 1)
        root.addLayout(selectors)

        split = QSplitter(Qt.Orientation.Horizontal)
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        video_grid = QGridLayout()
        video_grid.setSpacing(6)
        self.video_labels = {}
        for number in range(1, 5):
            camera_id = f"cam_{number}"
            label = QLabel(f"Камера {number} · нет видео")
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setMinimumSize(220, 150)
            label.setStyleSheet("background:#17191d;color:#cbd5e1;border-radius:6px;")
            self.video_labels[camera_id] = label
            video_grid.addWidget(label, (number-1)//2, (number-1)%2)
        lv.addLayout(video_grid, 1)
        playback = QHBoxLayout()
        self.play_button = QPushButton("Воспроизвести")
        self.play_button.setEnabled(False)
        self.play_button.clicked.connect(self.toggle_playback)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 0)
        self.slider.setEnabled(False)
        self.slider.valueChanged.connect(self.show_frame)
        self.frame_label = QLabel("Кадр —")
        playback.addWidget(self.play_button)
        playback.addWidget(self.slider, 1)
        playback.addWidget(self.frame_label)
        lv.addLayout(playback)

        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        self.status = QLabel()
        self.status.setObjectName("statusLabel")
        rv.addWidget(self.status)
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Параметр", "Значение"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setStyleSheet("QTableWidget { background-color: #FFFFFF; alternate-background-color: #F4F6FA; color: #202938; gridline-color: #D9E0EA; border: 1px solid #C8D2E0; selection-background-color: #DCE8F7; selection-color: #202938; } QHeaderView::section { background-color: #E8EDF4; color: #202938; font-weight: 600; padding: 7px; border: 1px solid #D3DBE6; }")
        self.table.setAlternatingRowColors(True)
        self.table.setMaximumHeight(205)
        rv.addWidget(self.table)
        self.speed_plot = TrendPlot("Скорость выбранного ориентира", "px/s")
        self.angle_plot = TrendPlot("Угол выбранного сустава", "град")
        self.angular_plot = TrendPlot("Угловая скорость сустава", "град/с")
        rv.addWidget(self.speed_plot, 1)
        rv.addWidget(self.angle_plot, 1)
        rv.addWidget(self.angular_plot, 1)
        split.addWidget(left)
        split.addWidget(right)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        root.addWidget(split, 1)

    def refresh_sessions(self):
        current = self.session_combo.currentData()
        self.session_combo.blockSignals(True)
        self.session_combo.clear()
        processed = project_root() / "data" / "processed"
        sessions = []
        if processed.exists():
            for folder in processed.iterdir():
                if folder.is_dir() and (folder / "merged" / "synchronized_landmarks.csv").is_file():
                    sessions.append(folder)
        for folder in sorted(sessions, key=lambda p: p.stat().st_mtime, reverse=True):
            self.session_combo.addItem(folder.name, str(folder))
        if current:
            idx = self.session_combo.findData(current)
            if idx >= 0: self.session_combo.setCurrentIndex(idx)
        self.session_combo.blockSignals(False)
        if self.session_combo.count():
            self.load_session(Path(self.session_combo.currentData()))
        else:
            self._release_video()
            self.status.setText("Нет обработанных сессий. Сначала выполните анализ.")

    def session_changed(self, index):
        path = self.session_combo.currentData()
        if path: self.load_session(Path(path))

    def load_session(self, root: Path):
        self._release_video()
        files = {
            "landmarks": root / "merged" / "synchronized_landmarks.csv",
            "metrics": root / "metrics" / "hand_metrics.csv",
            "velocities": root / "dynamics" / "landmark_velocities.csv",
            "angular": root / "dynamics" / "joint_angular_velocities.csv",
        }
        missing = [str(p) for p in files.values() if not p.is_file()]
        if missing:
            self.status.setText("Обработка сессии не завершена: отсутствуют выходные файлы.")
            return
        try:
            data = {k: pd.read_csv(v) for k, v in files.items()}
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка чтения результатов", str(exc))
            return
        self.root_dir = root
        self.landmarks, self.metrics = data["landmarks"], data["metrics"]
        self.velocities, self.angular = data["velocities"], data["angular"]
        self.landmark_lookup = {}
        for row in self.landmarks.itertuples():
            if pd.notna(row.x_px) and pd.notna(row.y_px):
                key = (str(row.camera), int(row.sync_index))
                self.landmark_lookup.setdefault(key, {})[int(row.landmark_id)] = (
                    int(round(float(row.x_px))), int(round(float(row.y_px)))
                )
        angles = [c for c in self.metrics.columns if c.endswith("_flexion_deg")]
        self.angle_combo.blockSignals(True)
        self.angle_combo.clear()
        self.angle_combo.addItems(angles)
        self.angle_combo.blockSignals(False)
        self.open_camera()
        self.status.setText(f"Загружена сессия {root.name}")

    def refresh_selected_camera(self, _):
        if self.root_dir:
            self.update_metrics(self.camera_combo.currentText())
            self.refresh_plots()

    def open_camera(self):
        if not self.root_dir: return
        sync = self.root_dir / "synchronized"
        counts = []
        for number in range(1, 5):
            camera = f"cam_{number}"
            video = next((sync / f"{camera}_synced{ext}" for ext in (".avi", ".mp4")
                          if (sync / f"{camera}_synced{ext}").is_file()), None)
            if video is None:
                self.status.setText(f"Не найден синхронизированный файл {camera}.")
                self._release_video()
                return
            cap = cv2.VideoCapture(str(video))
            if not cap.isOpened():
                cap.release()
                self.status.setText(f"Не удалось открыть видео {video.name}")
                self._release_video()
                return
            self.caps[camera] = cap
            counts.append(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        self.frame_count = min(counts) if counts else 0
        fps_values = [cap.get(cv2.CAP_PROP_FPS) for cap in self.caps.values()]
        valid_fps = [fps for fps in fps_values if fps and 0 < fps <= 240]
        self.fps = min(valid_fps) if valid_fps else 60.0
        self.playback_interval_ms = 5
        self.decoder_next_index = {camera: 0 for camera in self.caps}
        self.current_frame = 0
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(0, self.frame_count - 1))
        self.slider.setValue(0)
        self.slider.setEnabled(self.frame_count > 0)
        self.slider.blockSignals(False)
        self.play_button.setEnabled(self.frame_count > 0)
        self.show_frame(0)

    def _release_video(self):
        self.timer.stop()
        for cap in self.caps.values():
            cap.release()
        self.caps.clear()
        self.decoder_next_index.clear()
        self.play_button.setText("Воспроизвести")
        self.play_button.setEnabled(False)

    def toggle_playback(self):
        if not self.caps: return
        if self.timer.isActive():
            self.timer.stop()
            self.play_button.setText("Воспроизвести")
        else:
            self.play_start_frame = self.current_frame
            self.play_clock.start()
            self.timer.start(self.playback_interval_ms)
            self.play_button.setText("Пауза")

    def next_frame(self):
        if not self.caps:
            return
        elapsed_ms = self.play_clock.elapsed()
        target = self.play_start_frame + int(elapsed_ms * self.fps / 1000.0)
        target = min(target, self.frame_count - 1)
        if target > self.current_frame:
            self.show_frame(target, seek=False)
            self.slider.blockSignals(True)
            self.slider.setValue(target)
            self.slider.blockSignals(False)
        if target >= self.frame_count - 1:
            self.timer.stop()
            self.play_button.setText("Воспроизвести")

    def show_frame(self, index, seek=True):
        if not self.caps: return
        self.current_frame = int(index)
        for camera, cap in self.caps.items():
            next_index = self.decoder_next_index.get(camera, 0)
            if seek or index < next_index:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
                next_index = int(index)
            while next_index < index:
                if not cap.grab():
                    break
                next_index += 1
            ok, frame = cap.read()
            if not ok:
                continue
            self.decoder_next_index[camera] = int(index) + 1
            points = self.landmark_lookup.get((camera, int(index)), {})
            h, w = frame.shape[:2]
            for a, b in CONNECTIONS:
                if a in points and b in points:
                    if all(0 <= v[0] < w and 0 <= v[1] < h for v in (points[a], points[b])):
                        cv2.line(frame, points[a], points[b], (60, 220, 100), 2)
            for x, y in points.values():
                if 0 <= x < w and 0 <= y < h:
                    cv2.circle(frame, (x, y), 4, (30, 80, 255), -1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            hh, ww, ch = rgb.shape
            image = QImage(rgb.data, ww, hh, ch*ww, QImage.Format.Format_RGB888).copy()
            label = self.video_labels[camera]
            label.setPixmap(QPixmap.fromImage(image).scaled(
                label.size(), Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation))
        self.frame_label.setText(f"Кадр {self.current_frame+1}/{self.frame_count}")
        if seek or not self.timer.isActive():
            self.update_metrics(self.camera_combo.currentText())
            self.refresh_plots()

    def update_metrics(self, camera):
        data = self.metrics[(self.metrics.camera == camera) &
                            (self.metrics.sync_index == self.current_frame)]
        self.table.setRowCount(0)
        if data.empty: return
        row = data.iloc[0]
        fields = [
            ("Ширина ладони", "palm_width_px"), ("Длина ладони", "palm_length_px"),
            ("Большой палец", "thumb_length_px"), ("Указательный палец", "index_length_px"),
            ("Средний палец", "middle_length_px"), ("Безымянный палец", "ring_length_px"),
            ("Мизинец", "little_length_px")
        ]
        for label, column in fields:
            value = row.get(column)
            if pd.notna(value):
                self._add_metric(label, f"{float(value):.2f} px")
        angle = self.angle_combo.currentText()
        if angle and angle in row and pd.notna(row[angle]):
            self._add_metric(angle, f"{float(row[angle]):.2f}°")

    def _add_metric(self, label, value):
        n = self.table.rowCount()
        self.table.insertRow(n)
        self.table.setItem(n, 0, QTableWidgetItem(label))
        self.table.setItem(n, 1, QTableWidgetItem(value))

    @staticmethod
    def _time_seconds(data):
        t = pd.to_numeric(data["camera_cfr_ns"], errors="coerce")
        return (t - t.min()) / 1e9

    def refresh_plots(self, *_):
        if self.root_dir is None or self.metrics.empty: return
        camera = self.camera_combo.currentText()
        frame = self.current_frame
        landmark = int(self.landmark_combo.currentText())
        angle = self.angle_combo.currentText()

        vel = self.velocities[(self.velocities.camera == camera) &
                              (self.velocities.landmark_id == landmark)].sort_values("sync_index")
        if not vel.empty:
            t = self._time_seconds(vel)
            current = vel[vel.sync_index == frame]
            cursor = float(self._time_seconds(current).iloc[0]) if not current.empty else None
            self.speed_plot.set_series(t, vel.speed_px_s, cursor)
        else: self.speed_plot.set_series([], [])

        metric = self.metrics[self.metrics.camera == camera].sort_values("sync_index")
        if angle and angle in metric and not metric.empty:
            t = self._time_seconds(metric)
            current = metric[metric.sync_index == frame]
            cursor = float(self._time_seconds(current).iloc[0]) if not current.empty else None
            self.angle_plot.set_series(t, metric[angle], cursor)
        else: self.angle_plot.set_series([], [])

        angular = self.angular[(self.angular.camera == camera) &
                               (self.angular.joint_angle == angle)].sort_values("sync_index")
        if not angular.empty:
            t = self._time_seconds(angular)
            current = angular[angular.sync_index == frame]
            cursor = float(self._time_seconds(current).iloc[0]) if not current.empty else None
            self.angular_plot.set_series(t, angular.angular_velocity_deg_s, cursor)
        else: self.angular_plot.set_series([], [])

    def shutdown(self):
        self._release_video()
