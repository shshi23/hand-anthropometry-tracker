
APP_STYLE = """
QMainWindow {
    background-color: #F4F6FA;
}

QWidget {
    font-family: "Segoe UI";
    font-size: 14px;
    color: #202938;
}

/* Основной стиль кнопок */
QPushButton {
    background-color: #315C91;
    color: #FFFFFF;
    border: 1px solid #315C91;
    border-radius: 6px;
    padding: 8px 14px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #416FA8;
    border-color: #416FA8;
}
QPushButton:pressed {
    background-color: #244A78;
    border-color: #244A78;
}
QPushButton:disabled {
    background-color: #D7DEE8;
    color: #78869A;
    border-color: #D7DEE8;
}


/* Светлые системные диалоги и подтверждения */
QMessageBox {
    background-color: #FFFFFF;
    color: #202938;
}
QMessageBox QLabel {
    background-color: transparent;
    color: #202938;
    min-width: 260px;
}
QMessageBox QPushButton {
    min-width: 88px;
    padding: 7px 14px;
}
QFileDialog, QDialog {
    background-color: #F4F6FA;
    color: #202938;
}
QFileDialog QLabel, QDialog QLabel {
    color: #202938;
}

/* Выпадающие списки */
QComboBox {
    background-color: #FFFFFF;
    color: #202938;
    border: 1px solid #C8D2E0;
    border-radius: 6px;
    padding: 7px 10px;
    min-height: 22px;
}

QComboBox:hover {
    border: 1px solid #315C91;
}

QComboBox:focus {
    border: 1px solid #315C91;
}

QComboBox QAbstractItemView {
    background-color: #FFFFFF;
    color: #202938;
    selection-background-color: #315C91;
    selection-color: #FFFFFF;
    border: 1px solid #C8D2E0;
    outline: none;
}

/* Числовые поля */
QSpinBox {
    background-color: #FFFFFF;
    color: #202938;
    border: 1px solid #C8D2E0;
    border-radius: 6px;
    padding: 6px 8px;
}

QSpinBox:focus {
    border: 1px solid #315C91;
}

#sidebar {
    background-color: #172235;
}

#logo {
    color: #FFFFFF;
    font-size: 21px;
    font-weight: 700;
}

#logoSubtitle {
    color: #9BAAC0;
    font-size: 11px;
}

#navButton {
    color: #C4CDDA;
    background-color: transparent;
    border: none;
    border-radius: 7px;
    padding: 13px 12px;
    text-align: left;
    font-size: 13px;
}

#navButton:hover {
    background-color: #283950;
    color: #FFFFFF;
}

#navButton:checked {
    background-color: #315C91;
    color: #FFFFFF;
    font-weight: 600;
}

#versionLabel {
    color: #77869B;
    font-size: 11px;
}

#pageTitle {
    font-size: 27px;
    font-weight: 700;
    color: #202938;
}

#pageSubtitle {
    color: #718096;
    font-size: 13px;
}

#sectionTitle {
    font-size: 18px;
    font-weight: 600;
    margin-top: 15px;
}

#infoCard {
    background-color: #FFFFFF;
    border: 1px solid #E5EAF1;
    border-radius: 10px;
    min-height: 115px;
}

#cardValue {
    color: #315C91;
    font-size: 25px;
    font-weight: 700;
}

#cardDescription {
    color: #718096;
    font-size: 12px;
}

#workflowStep {
    background-color: #FFFFFF;
    border: 1px solid #E5EAF1;
    border-radius: 7px;
    padding: 13px;
    color: #344256;
}

#statusLabel {
    color: #315C91;
    background-color: #E5EDF8;
    border-radius: 6px;
    padding: 12px;
    margin-top: 20px;
}
"""
