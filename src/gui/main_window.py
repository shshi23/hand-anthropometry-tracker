
from PyQt6.QtWidgets import (
    QMainWindow,
    QWidget,
    QHBoxLayout,
    QVBoxLayout,
    QPushButton,
    QLabel,
    QStackedWidget,
    QFrame,
)

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QCursor

from src.gui.pages.dashboard_page import DashboardPage
from src.gui.pages.placeholder_page import PlaceholderPage
from src.gui.pages.capture_page import CapturePage
from src.gui.pages.analysis_page import AnalysisPage
from src.gui.pages.results_page import ResultsPage
from src.gui.pages.database_page import DatabasePage


class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()

        self.setWindowTitle(
            "Hand Anthropometry Tracker"
        )

        self.resize(1440, 900)
        self.setMinimumSize(1100, 700)

        self.navigation_buttons = []

        self.init_ui()

    def init_ui(self):

        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # Боковая панель
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(245)

        sidebar_layout = QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(
            16, 25, 16, 20
        )
        sidebar_layout.setSpacing(10)

        logo = QLabel("HAND TRACKER")
        logo.setObjectName("logo")

        logo_subtitle = QLabel(
            "Anthropometry System"
        )
        logo_subtitle.setObjectName("logoSubtitle")

        sidebar_layout.addWidget(logo)
        sidebar_layout.addWidget(logo_subtitle)
        sidebar_layout.addSpacing(30)

        # Центральная область
        self.pages = QStackedWidget()

        self.pages.addWidget(DashboardPage())

        # Полноценная страница захвата
        self.capture_page = CapturePage()
        self.pages.addWidget(self.capture_page)

        self.analysis_page = AnalysisPage()
        self.pages.addWidget(self.analysis_page)

        self.results_page = ResultsPage()
        self.pages.addWidget(self.results_page)

        self.database_page = DatabasePage()
        self.pages.addWidget(self.database_page)

        navigation = [
            ("Главная панель", 0),
            ("Сбор данных", 1),
            ("Анализ видеозаписей", 2),
            ("Результаты", 3),
            ("База данных", 4),
        ]

        for text, index in navigation:

            button = QPushButton(text)
            button.setObjectName("navButton")
            button.setCheckable(True)

            button.setCursor(
                QCursor(
                    Qt.CursorShape.PointingHandCursor
                )
            )

            button.clicked.connect(
                lambda checked, i=index: self.switch_page(i)
            )

            sidebar_layout.addWidget(button)
            self.navigation_buttons.append(button)

        sidebar_layout.addStretch()

        version = QLabel("Version 1.0")
        version.setObjectName("versionLabel")

        sidebar_layout.addWidget(version)

        main_layout.addWidget(sidebar)
        main_layout.addWidget(self.pages)

        self.switch_page(0)

    def switch_page(self, index: int):

        self.pages.setCurrentIndex(index)
        if index == 2:
            self.analysis_page.refresh_recordings()
        elif index == 3:
            self.results_page.refresh_sessions()
        elif index == 4:
            self.database_page.refresh()

        for i, button in enumerate(
            self.navigation_buttons
        ):
            button.setChecked(i == index)

    def closeEvent(self, event):
        """Корректное завершение захвата при закрытии GUI."""

        self.capture_page.shutdown()
        self.analysis_page.shutdown()
        self.results_page.shutdown()
        event.accept()
