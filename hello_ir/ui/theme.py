"""Unified dark studio theme and color palette for the PyQt6 UI."""

CHANNEL_COLORS = {
    "R": "#ef4444",
    "G": "#22c55e",
    "B": "#3b82f6",
    "IR": "#d946ef",
    "VIIL": "#06b6d4",
}

DARK_STYLESHEET = """
QMainWindow, QDialog {
    background-color: #12151b;
    color: #e5e7eb;
}

QWidget {
    color: #e5e7eb;
    font-family: "Inter", "Segoe UI", "Noto Sans", sans-serif;
    font-size: 12px;
}

QScrollArea, QScrollArea > QWidget, QScrollArea > QWidget > QWidget {
    background-color: #12151b;
    border: none;
}

QFrame[card="true"] {
    background-color: #181c24;
    border: 1px solid #2a303d;
    border-radius: 8px;
}

QLabel[cardTitle="true"] {
    color: #f1f5f9;
    font-size: 12px;
    font-weight: 700;
    padding-bottom: 6px;
    border-bottom: 1px solid #262d3a;
    background: transparent;
}

QGroupBox {
    background-color: #181c24;
    border: 1px solid #2a303d;
    border-radius: 8px;
    margin-top: 22px;
    padding: 12px 10px 10px 10px;
    font-weight: 600;
}

QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 8px;
    top: 2px;
    padding: 0 4px;
    color: #e2e8f0;
    background-color: transparent;
}

QTabWidget::pane {
    border: 1px solid #2a303d;
    border-radius: 6px;
    background-color: #141820;
    top: -1px;
}

QTabBar::tab {
    background-color: #181c24;
    color: #94a3b8;
    border: 1px solid #2a303d;
    border-bottom: none;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    padding: 7px 16px;
    margin-right: 3px;
    font-weight: 500;
}

QTabBar::tab:selected {
    background-color: #1f2633;
    color: #f8fafc;
    border-color: #3b82f6;
    font-weight: 600;
}

QTabBar::tab:hover:!selected {
    background-color: #1d222d;
    color: #e2e8f0;
}

QPushButton {
    background-color: #252b37;
    color: #f1f5f9;
    border: 1px solid #363f50;
    border-radius: 5px;
    padding: 5px 11px;
    font-weight: 500;
}

QPushButton:hover {
    background-color: #2f3747;
    border-color: #4b5568;
}

QPushButton:pressed {
    background-color: #1e2430;
}

QPushButton:disabled {
    background-color: #1a1e26;
    color: #64748b;
    border-color: #252a35;
}

QPushButton[accent="primary"] {
    background-color: #2563eb;
    border-color: #3b82f6;
    color: #ffffff;
    font-weight: 600;
}

QPushButton[accent="primary"]:hover {
    background-color: #1d4ed8;
}

QPushButton[accent="success"] {
    background-color: #16a34a;
    border-color: #22c55e;
    color: #ffffff;
    font-weight: 600;
}

QPushButton[accent="success"]:hover {
    background-color: #15803d;
}

QPushButton[accent="warning"]:checked {
    background-color: #d97706;
    border-color: #f59e0b;
    color: #ffffff;
    font-weight: 600;
}

QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox {
    background-color: #141820;
    color: #f1f5f9;
    border: 1px solid #333b4a;
    border-radius: 5px;
    padding: 4px 8px;
    min-height: 20px;
}

QComboBox:hover, QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover {
    border-color: #4b5568;
}

QComboBox:focus, QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border-color: #3b82f6;
}

QComboBox::drop-down {
    border: none;
    width: 20px;
}

QComboBox QAbstractItemView {
    background-color: #181c24;
    color: #f1f5f9;
    border: 1px solid #363f50;
    selection-background-color: #2563eb;
}

QSlider::groove:horizontal {
    height: 5px;
    background: #2b3240;
    border-radius: 3px;
}

QSlider::handle:horizontal {
    background: #60a5fa;
    border: 1px solid #93c5fd;
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 7px;
}

QSlider::sub-page:horizontal {
    background: #2563eb;
    border-radius: 3px;
}

QCheckBox {
    spacing: 6px;
}

QCheckBox::indicator {
    width: 15px;
    height: 15px;
    border-radius: 3px;
    border: 1px solid #475569;
    background: #141820;
}

QCheckBox::indicator:checked {
    background: #2563eb;
    border-color: #60a5fa;
}

QScrollBar:vertical {
    background: #141820;
    width: 9px;
    margin: 0;
}

QScrollBar::handle:vertical {
    background: #333b4a;
    min-height: 24px;
    border-radius: 4px;
}

QScrollBar::handle:vertical:hover {
    background: #475569;
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}

QStatusBar {
    background-color: #161a22;
    color: #cbd5e1;
    border-top: 1px solid #2a303d;
}

QToolTip {
    background-color: #1e2430;
    color: #f1f5f9;
    border: 1px solid #3b4559;
    padding: 4px 6px;
    border-radius: 4px;
}
"""
