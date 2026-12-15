
from PyQt6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QFrame,
)

class DashboardPage(QWidget):
    def __init__(self):
        super().__init__()
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(30, 25, 30, 25)
        layout.setSpacing(22)

        title = QLabel("Главная панель")
        title.setObjectName("pageTitle")

        subtitle = QLabel(
            "Программный комплекс определения "
            "антропометрических и динамических параметров кисти"
        )
        subtitle.setObjectName("pageSubtitle")

        layout.addWidget(title)
        layout.addWidget(subtitle)

        cards_layout = QHBoxLayout()
        cards_layout.setSpacing(16)

        cards = [
            ("4", "Канала видеозаписи"),
            ("21", "Ориентир кисти"),
            ("MediaPipe", "Модель детекции"),
            ("SQLite", "Планируемое хранилище"),
        ]

        for value, description in cards:
            card = QFrame()
            card.setObjectName("infoCard")

            card_layout = QVBoxLayout(card)
            card_layout.setContentsMargins(20, 20, 20, 20)

            value_label = QLabel(value)
            value_label.setObjectName("cardValue")

            description_label = QLabel(description)
            description_label.setObjectName("cardDescription")

            card_layout.addWidget(value_label)
            card_layout.addWidget(description_label)
            card_layout.addStretch()

            cards_layout.addWidget(card)

        layout.addLayout(cards_layout)

        section_title = QLabel("Рабочий процесс")
        section_title.setObjectName("sectionTitle")

        layout.addWidget(section_title)

        steps = [
            "01  Загрузка видеозаписей с камер",
            "02  Автоматическое обнаружение ориентиров кисти",
            "03  Расчёт антропометрических параметров",
            "04  Расчёт динамических характеристик",
            "05  Визуализация и сохранение результатов",
        ]

        for step in steps:
            label = QLabel(step)
            label.setObjectName("workflowStep")
            layout.addWidget(label)

        layout.addStretch()
