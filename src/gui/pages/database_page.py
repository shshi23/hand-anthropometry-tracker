from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QTableWidget,
    QTableWidgetItem, QHeaderView, QMessageBox, QFileDialog, QGroupBox,
    QFormLayout, QSplitter
)

from src.database.database_manager import DatabaseManager


class DatabasePage(QWidget):
    """Просмотр и экспорт сохранённых численных данных экспериментальных сессий."""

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
        header.addWidget(self.refresh_button)
        root.addLayout(header)

        splitter = QSplitter(Qt.Orientation.Vertical)
        sessions_group = QGroupBox("Экспериментальные сессии")
        sessions_layout = QVBoxLayout(sessions_group)
        self.sessions_table = QTableWidget(0, 7)
        self.sessions_table.setHorizontalHeaderLabels([
            "Сессия", "Дата регистрации", "Камер", "Кадров",
            "FPS", "Траекторий", "Измерений"
        ])
        self.sessions_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.sessions_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.sessions_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.sessions_table.verticalHeader().setVisible(False)
        self.sessions_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )
        self.sessions_table.horizontalHeader().setStretchLastSection(True)
        self.sessions_table.itemSelectionChanged.connect(self.show_selected)
        sessions_layout.addWidget(self.sessions_table)
        splitter.addWidget(sessions_group)

        details_group = QGroupBox("Состав выбранной сессии")
        details_layout = QVBoxLayout(details_group)
        self.details_label = QLabel("Выберите сессию в таблице.")
        self.details_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.details_label.setWordWrap(True)
        details_layout.addWidget(self.details_label)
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
        details_layout.addLayout(actions)
        splitter.addWidget(details_group)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        root.addWidget(splitter, 1)

        self.database_path_label = QLabel(f"Файл базы данных: {self.db.path}")
        self.database_path_label.setObjectName("pageSubtitle")
        self.database_path_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        root.addWidget(self.database_path_label)
        self.refresh()

    def refresh(self):
        selected_id = self._selected_id()
        # Однократно регистрируем в SQLite ранее обработанные сессии,
        # чтобы база не оставалась пустой после обновления приложения.
        known = {row["session_key"] for row in self.db.list_sessions()}
        root = Path(__file__).resolve().parents[3]
        processed_root = root / "data" / "processed"
        recordings_root = root / "data" / "recordings"
        if processed_root.is_dir():
            for processed in processed_root.iterdir():
                source = recordings_root / processed.name
                if (processed.is_dir() and processed.name not in known and source.is_dir()
                        and (processed / "merged" / "synchronized_landmarks.csv").is_file()
                        and (processed / "metrics" / "hand_metrics.csv").is_file()):
                    try:
                        self.db.import_session(processed.name, source, processed)
                    except Exception:
                        # Не блокируем открытие базы из-за одной неполной/повреждённой сессии.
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
                str(session["trajectory_count"]), str(session["metric_count"] + session["dynamics_count"])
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
            self.details_label.setText("База пока не содержит обработанных сессий. Выполните анализ видеозаписи — данные будут добавлены автоматически.")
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
        camera_text = "\n".join(
            f'• {row["camera"]}: {row["points"]:,} координатных записей, '
            f'{row["landmarks"]} ориентиров'.replace(",", " ")
            for row in cameras
        ) or "Данные камер отсутствуют"
        type_names = {
            "metric": "Антропометрические измерения",
            "velocity": "Линейные скорости ориентиров",
            "angular_velocity": "Угловые скорости суставов",
            "dynamics_summary": "Сводка динамики"
        }
        measurement_text = "\n".join(
            f'• {type_names.get(row["record_type"], row["record_type"])}: {row["records"]:,} записей'.replace(",", " ")
            for row in types
        ) or "Измерения отсутствуют"
        duration = f'{session["duration_seconds"]:.2f} с' if session["duration_seconds"] is not None else "—"
        self.details_label.setText(
            f'<b>{session["session_key"]}</b> · статус: {session["status"]}<br>'
            f'Продолжительность: {duration} · Частота: {session["fps"] or "—"} FPS<br><br>'
            f'<b>Траектории по камерам</b><br>{camera_text.replace(chr(10), "<br>")}<br><br>'
            f'<b>Сохранённые измерения</b><br>{measurement_text.replace(chr(10), "<br>")}<br><br>'
            f'<span style="color:#64748b">Исходные видео и CSV не копируются в SQLite и не изменяются.</span>'
        )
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
            self.db.export_session_csv(session_id, __import__("pathlib").Path(directory))
            QMessageBox.information(self, "Экспорт завершён", f"Таблицы экспортированы в:\n{directory}")
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка экспорта", str(exc))

    def delete_selected(self):
        session_id = self._selected_id()
        if session_id is None:
            return
        answer = QMessageBox.question(
            self, "Удаление из базы",
            "Удалить численные данные этой сессии из SQLite?\n"
            "Исходные видео, обработанные видео и CSV-файлы на диске не будут удалены.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.db.delete_session(session_id)
            self.refresh()
