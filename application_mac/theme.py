from PySide6.QtGui import QPalette,QColor

STYLE = """
QWidget { background: #171c22; color: #e2e8ee; font-family: "Barlow", "Avenir Next", "Segoe UI", sans-serif; font-size: 15px; }
QFrame#sidebar, QFrame#sidebar QLabel, QListWidget { background: #10151a; }
QFrame#sidebar { border-right: 1px solid #35404b; }
QFrame#sidebar QLabel#heading { font-size: 21px; }
QListWidget { border: 0; outline: 0; }
QListWidget::item { padding: 9px 5px; border-left: 3px solid transparent; }
QListWidget::item:selected { background: #223b4b; border-left-color: #73c9ff; color: white; }
QFrame#commandCard { background: #202830; border: 1px solid #384451; border-radius: 2px; }
QFrame#commandCard QLabel, QWidget#details { background: transparent; }
QPushButton, QComboBox, QSpinBox, QLineEdit { background: #29333d; color: #e8eef4; padding: 6px 10px;
    border: 1px solid #465360; border-radius: 2px; min-height: 21px; }
QSpinBox, QLineEdit { background: #12181f; }
QPushButton:hover, QComboBox:hover { background: #34434e; border-color: #738597; }
QPushButton:checked, QPushButton:pressed { background: #324c60; }
QPushButton#primary { background: #79bfe9; color: #101923; font-weight: bold; border-color: #79bfe9; }
QPushButton#primary:hover { background: #9bd5f7; }
QPushButton:disabled, QComboBox:disabled, QSpinBox:disabled, QLineEdit:disabled { color: #96a0aa; background: #20272e; border-color: #39434c; }
QPushButton:focus, QComboBox:focus, QSpinBox:focus, QLineEdit:focus { border-color: #76c6fa; }
QComboBox QAbstractItemView { background: #202832; color: #e8eef4; selection-background-color: #355368; }
QLabel#request, QLabel#heading { font-family: "IBM Plex Mono", "Menlo", "Consolas", monospace; font-weight: bold; }
QLabel#request { font-size: 17px; }
QLabel#heading { font-size: 24px; }
QCheckBox { padding: 5px; }
QScrollBar { background: #202830; }
"""

def apply_theme(app):
    app.setStyle('Fusion')
    palette=QPalette()
    for role,color in [(QPalette.Window,'#171c22'),(QPalette.WindowText,'#e2e8ee'),
                       (QPalette.Base,'#12181f'),(QPalette.Text,'#e2e8ee'),(QPalette.Button,'#29333d'),
                       (QPalette.ButtonText,'#e8eef4'),(QPalette.Highlight,'#355368'),
                       (QPalette.HighlightedText,'#ffffff'),(QPalette.PlaceholderText,'#9aa8b5')]:
        palette.setColor(role,QColor(color))
    app.setPalette(palette)
    app.setStyleSheet(STYLE)
