from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QPalette, QColor
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QTableWidget,
    QTableWidgetItem, QHeaderView, QMessageBox, QFileDialog, QGroupBox,
    QAbstractItemView
)

from src.database.database_manager import DatabaseManager


class DatabasePage(QWidget):
    """Просмотр и экспорт численных результатов экспериментальных сессий."""

    def __init__(self):
        super().__init__()
        self.db = DatabaseManager()
        self._session_ids = []

        root = QVBoxLayout(self)
        root.setContentsMargins(26, 22, 26, 22)
        root.setSpacing(12)

        header = QHBoxLayout()
        titles = QVBoxLayout()
        title = QLabel("База данных")
        title.setObjectName("pageTitle")
        subtitle = QLabel(
            "Экспериментальные сессии, траектории суставных ориентиров "
            "и рассчитанные параметры. Видео и исходные CSV хранятся отдельно."
        )
        subtitle.setObjectName("pageSubtitle")
        subtitle.setWordWrap(True)
        titles.addWidget(title)
        titles.addWidget(subtitle)
        header.addLayout(titles, 1)
        self.refresh_button = QPushButton("Обновить")
        self.refresh_button.clicked.connect(self.refresh)
        header.addWidget(self.refresh_button, 0, Qt.AlignmentFlag.AlignTop)
        root.addLayout(header)

        sessions_group = QGroupBox("Экспериментальные сессии")
        sessions_layout = QVBoxLayout(sessions_group)
        sessions_layout.setContentsMargins(10, 10, 10, 10)
        self.sessions_table = QTableWidget(0, 7)
        self.sessions_table.setHorizontalHeaderLabels([
            "Сессия", "Дата регистрации", "Камер", "Кадров",
            "FPS", "Траекторий", "Измерений"
        ])
        self.sessions_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.sessions_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.sessions_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.sessions_table.setAlternatingRowColors(True)
        self.sessions_table.setShowGrid(True)
        self.sessions_table.setGridStyle(Qt.PenStyle.SolidLine)
        self.sessions_table.verticalHeader().setVisible(False)
        self.sessions_table.verticalHeader().setDefaultSectionSize(30)
        self.sessions_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )
        self.sessions_table.horizontalHeader().setStretchLastSection(True)
        self.sessions_table.setStyleSheet("""
            QTableWidget {
                background-color: #FFFFFF;
                alternate-background-color: #F3F6FA;
                color: #202938;
                gridline-color: #DCE3EC;
                border: 1px solid #DCE3EC;
                border-radius: 5px;
                selection-background-color: #DCE9F8;
                selection-color: #172235;
                outline: 0;
            }
            QTableWidget::item {
                padding: 5px 7px;
                border: none;
                color: #202938;
                background-color: transparent;
            }
            QTableWidget::item:selected {
                background-color: #DCE9F8;
                color: #172235;
            }
            QHeaderView::section {
                background-color: #E9EEF5;
                color: #26364A;
                padding: 7px 8px;
                border: none;
                border-right: 1px solid #D5DDE8;
                border-bottom: 1px solid #D5DDE8;
                font-weight: 600;
            }
            QTableCornerButton::section {
                background-color: #E9EEF5;
                border: none;
                border-right: 1px solid #D5DDE8;
                border-bottom: 1px solid #D5DDE8;
            }
        """)
        palette = self.sessions_table.palette()
        palette.setColor(QPalette.ColorRole.Base, QColor("#FFFFFF"))
        palette.setColor(QPalette.ColorRole.AlternateBase, QColor("#F3F6FA"))
        palette.setColor(QPalette.ColorRole.Text, QColor("#202938"))
        palette.setColor(QPalette.ColorRole.Button, QColor("#E9EEF5"))
        palette.setColor(QPalette.ColorRole.ButtonText, QColor("#26364A"))
        palette.setColor(QPalette.ColorRole.Highlight, QColor("#DCE9F8"))
        palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#172235"))
        self.sessions_table.setPalette(palette)
        self.sessions_table.itemSelectionChanged.connect(self.show_selected)
        sessions_layout.addWidget(self.sessions_table)
        root.addWidget(sessions_group, 2)

        details_group = QWidget()
        details_root = QVBoxLayout(details_group)
        details_root.setContentsMargins(0, 4, 0, 4)
        details_root.setSpacing(12)
        summary_row = QHBoxLayout()
        summary_row.setSpacing(8)
        self.session_name_label = QLabel("Сессия не выбрана")
        self.session_name_label.setStyleSheet("font-size: 12pt; font-weight: 700; color: #202938;")
        self.status_label = QLabel("Статус: —")
        self.duration_label = QLabel("Длительность: —")
        self.fps_label = QLabel("Частота: —")
        self.frames_label = QLabel("Кадров: —")
        for item in (self.status_label, self.duration_label, self.fps_label, self.frames_label):
            item.setStyleSheet("QLabel { background: #E9EEF5; color: #26364A; border: 1px solid #D8E0EA; border-radius: 5px; padding: 7px 9px; }")
        summary_row.addWidget(self.session_name_label, 1)
        summary_row.addWidget(self.status_label)
        summary_row.addWidget(self.duration_label)
        summary_row.addWidget(self.fps_label)
        summary_row.addWidget(self.frames_label)
        details_root.addLayout(summary_row)
        camera_columns = QHBoxLayout()
        camera_columns.setSpacing(24)
        self.camera_count_labels = {}
        for pair in ((1, 2), (3, 4)):
            column = QVBoxLayout()
            column.setSpacing(14)
            for number in pair:
                block = QVBoxLayout()
                block.setSpacing(5)
                heading = QLabel("Камера " + str(number))
                heading.setStyleSheet("font-weight: 700; color: #202938; font-size: 11pt;")
                label = QLabel("Координатных записей: —\\nУгловые скорости суставов: —\\nЛинейные скорости ориентиров: —\\nАнтропометрические измерения: —")
                label.setStyleSheet("color: #344256; font-size: 10.5pt;")
                label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
                block.addWidget(heading)
                block.addWidget(label)
                column.addLayout(block)
                self.camera_count_labels["cam_" + str(number)] = label
            column.addStretch(1)
            camera_columns.addLayout(column, 1)
        # Центрируем блок камер между строкой сводки и кнопками действий.
        details_root.addStretch(1)
        details_root.addLayout(camera_columns)
        details_root.addStretch(1)
        actions = QHBoxLayout()
        self.export_button = QPushButton("Экспортировать данные в CSV")
        self.export_button.clicked.connect(self.export_selected)
        self.export_button.setEnabled(False)
        self.delete_button = QPushButton("Удалить сессию из базы")
        self.delete_button.clicked.connect(self.delete_selected)
        self.delete_button.setEnabled(False)
        actions.addWidget(self.export_button)
        actions.addWidget(self.delete_button)
        actions.addStretch()
        details_root.addLayout(actions)
        root.addWidget(details_group, 3)
        self.database_path_label = QLabel(f"Файл базы данных: {self.db.path}")
        self.database_path_label.setObjectName("pageSubtitle")
        self.database_path_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        root.addWidget(self.database_path_label)
        self.refresh()

    def refresh(self):
        selected_id = self._selected_id()
        known = {row["session_key"] for row in self.db.list_sessions()}
        project_root = Path(__file__).resolve().parents[3]
        processed_root = project_root / "data" / "processed"
        recordings_root = project_root / "data" / "recordings"
        if processed_root.is_dir():
            for processed in processed_root.iterdir():
                source = recordings_root / processed.name
                if (processed.is_dir() and processed.name not in known and source.is_dir()
                        and (processed / "merged" / "synchronized_landmarks.csv").is_file()
                        and (processed / "metrics" / "hand_metrics.csv").is_file()):
                    try:
                        self.db.import_session(processed.name, source, processed)
                    except Exception:
                        pass

        sessions = self.db.list_sessions()
        self.sessions_table.setRowCount(0)
        self._session_ids = []
        for session in sessions:
            row = self.sessions_table.rowCount()
            self.sessions_table.insertRow(row)
            self._session_ids.append(session["id"])
            imported = session["imported_at"].replace("T", " ")[:19]
            values = [
                session["session_key"], imported, str(session["camera_count"]),
                str(session["frame_count"] or "—"),
                f'{session["fps"]:.2f}' if session["fps"] else "—",
                f'{session["trajectory_count"]:,}'.replace(",", " "),
                f'{session["metric_count"] + session["dynamics_count"]:,}'.replace(",", " ")
            ]
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                if col in (2, 3, 4, 5, 6):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.sessions_table.setItem(row, col, item)

        if selected_id in self._session_ids:
            self.sessions_table.selectRow(self._session_ids.index(selected_id))
        elif self._session_ids:
            self.sessions_table.selectRow(0)
        else:
            self.session_name_label.setText("Нет зарегистрированных сессий")
            self.status_label.setText("Статус: —")
            self.duration_label.setText("Длительность: —")
            self.fps_label.setText("Частота: —")
            self.frames_label.setText("Кадров: —")
            for label in self.camera_count_labels.values():
                label.setText("Координатных записей: —" + chr(10) + "Угловые скорости суставов: —" + chr(10) + "Линейные скорости ориентиров: —" + chr(10) + "Антропометрические измерения: —")
            self.export_button.setEnabled(False)
            self.delete_button.setEnabled(False)

    def _selected_id(self):
        row = self.sessions_table.currentRow() if hasattr(self, "sessions_table") else -1
        return self._session_ids[row] if 0 <= row < len(self._session_ids) else None

    def show_selected(self):
        session_id = self._selected_id()
        if session_id is None:
            return
        result = self.db.get_session(session_id)
        if result is None:
            return
        session, cameras, types = result
        duration = (
            f'{session["duration_seconds"]:.2f} с'
            if session["duration_seconds"] is not None else "—"
        )
        self.session_name_label.setText(session["session_key"])
        self.status_label.setText(f'Статус: {session["status"]}')
        self.duration_label.setText(f'Длительность: {duration}')
        self.fps_label.setText(f'Частота: {session["fps"] or "—"} FPS')
        self.frames_label.setText(f'Кадров: {session["frame_count"] or "—"}')

        type_names = {
            "angular_velocity": "Угловые скорости суставов",
            "velocity": "Линейные скорости ориентиров",
            "metric": "Антропометрические измерения",
        }
        for camera_name, label in self.camera_count_labels.items():
            camera_data = next((item for item in cameras if item["camera"] == camera_name), None)
            counts = {"Координатных записей": camera_data["points"] if camera_data else 0,
                      "Угловые скорости суставов": 0,
                      "Линейные скорости ориентиров": 0,
                      "Антропометрические измерения": 0}
            for item in types:
                if item["camera"] == camera_name:
                    title = type_names.get(item["record_type"])
                    if title:
                        counts[title] = item["records"]
            lines = []
            for title, value in counts.items():
                lines.append(title + ": " + str(value))
            label.setText(chr(10).join(lines))
        self.export_button.setEnabled(True)
        self.delete_button.setEnabled(True)

    def export_selected(self):
        session_id = self._selected_id()
        if session_id is None:
            return
        directory = QFileDialog.getExistingDirectory(self, "Каталог экспорта CSV")
        if not directory:
            return
        try:
            self.db.export_session_csv(session_id, Path(directory))
            QMessageBox.information(
                self, "Экспорт завершён", f"Таблицы экспортированы в:\n{directory}"
            )
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка экспорта", str(exc))

    def delete_selected(self):
        session_id = self._selected_id()
        if session_id is None:
            return
        dialog = QMessageBox(self)
        dialog.setWindowTitle("Удаление из базы")
        dialog.setIcon(QMessageBox.Icon.NoIcon)
        dialog.setText(
            "Удалить численные данные этой сессии из SQLite?\n"
            "Исходные видео, обработанные видео и CSV-файлы на диске не будут удалены."
        )
        yes_button = dialog.addButton("Да", QMessageBox.ButtonRole.YesRole)
        no_button = dialog.addButton("Нет", QMessageBox.ButtonRole.NoRole)
        dialog.setDefaultButton(no_button)
        dialog.setMinimumWidth(480)
        dialog.setStyleSheet("""
            QMessageBox { background-color: #F4F6FA; color: #202938; }
            QMessageBox QLabel { background: transparent; color: #202938; min-width: 0px; font-size: 10pt; }
            QMessageBox QPushButton { background-color: #315C91; color: #FFFFFF; border: 1px solid #315C91; border-radius: 6px; min-width: 88px; padding: 8px 16px; font-weight: 600; }
            QMessageBox QPushButton:hover { background-color: #416FA8; }
        """)
        dialog.exec()
        if dialog.clickedButton() is yes_button:
            self.db.delete_session(session_id)
            self.refresh()
