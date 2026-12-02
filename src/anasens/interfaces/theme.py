"""Shared synthwave visual theme for AnaSens Qt applications.

Both the main :mod:`anasens.interfaces.gui_app` shell and standalone
mini-apps (such as Background Lab) import the stylesheet and backdrop
from here so every AnaSens window looks identical without duplicating
the paint code.
"""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPen, QRadialGradient
from PySide6.QtWidgets import QWidget

# Stylesheet applied by every top-level AnaSens window.  Keep widget
# object-name hooks (#card, #title, #subtitle, #sectionTitle, #subtleBody)
# stable so all apps share the same look and feel.
SYNTHWAVE_STYLESHEET = """
QMainWindow {
    background: #050816;
}
QWidget {
    color: #f5e9ff;
    font-family: "Trebuchet MS";
    font-size: 11pt;
    selection-background-color: #ff5ac8;
    selection-color: #090212;
}
QFrame#card {
    background: rgba(11, 8, 27, 0.84);
    border: 1px solid rgba(72, 227, 255, 0.65);
    border-radius: 18px;
}
QLabel#title {
    color: #ff5ac8;
    font-family: "Segoe UI Black";
    font-size: 28px;
    font-weight: 700;
    letter-spacing: 2px;
}
QLabel#subtitle {
    color: #8fe8ff;
    font-size: 11pt;
    font-weight: 600;
    letter-spacing: 1px;
}
QLabel#sectionTitle {
    color: #48e3ff;
    font-family: "Segoe UI Semibold";
    font-size: 14pt;
    font-weight: 700;
}
QLabel#subtleBody {
    color: #d7cdf4;
}
QTabWidget::pane {
    border: none;
    margin-top: 4px;
}
QTabBar::tab {
    background: rgba(12, 9, 31, 0.9);
    color: #d7cdf4;
    border: 1px solid rgba(72, 227, 255, 0.45);
    border-bottom: none;
    padding: 10px 18px;
    margin-right: 6px;
    border-top-left-radius: 12px;
    border-top-right-radius: 12px;
}
QTabBar::tab:selected {
    color: #fff7ff;
    background: rgba(255, 90, 200, 0.28);
    border-color: rgba(255, 90, 200, 0.8);
}
QPushButton {
    background: qlineargradient(
        x1: 0, y1: 0, x2: 1, y2: 0,
        stop: 0 #ff5ac8,
        stop: 1 #7c5cff
    );
    color: #fff7ff;
    border: 1px solid rgba(72, 227, 255, 0.55);
    border-radius: 10px;
    padding: 10px 16px;
    font-weight: 700;
}
QPushButton:hover {
    background: qlineargradient(
        x1: 0, y1: 0, x2: 1, y2: 0,
        stop: 0 #ff79d6,
        stop: 1 #8b6dff
    );
}
QPushButton:pressed {
    background: #5a35cc;
}
QPushButton:disabled {
    background: #54456e;
    color: #d3c3ea;
    border: 1px solid rgba(211, 195, 234, 0.25);
}
QComboBox, QLineEdit, QPlainTextEdit, QTextEdit, QSpinBox {
    background: rgba(9, 8, 30, 0.9);
    border: 1px solid rgba(255, 90, 200, 0.45);
    border-radius: 10px;
    padding: 8px;
    color: #f8f1ff;
}
QComboBox:hover, QLineEdit:hover, QPlainTextEdit:hover, QTextEdit:hover, QSpinBox:hover {
    border: 1px solid rgba(72, 227, 255, 0.7);
}
QComboBox:focus, QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus, QSpinBox:focus {
    border: 1px solid #48e3ff;
}
"""


class SynthwaveBackdrop(QWidget):
    """Paint a retro synthwave backdrop behind an app shell.

    Used as the central widget background for the main AnaSens window
    and standalone mini-apps so every window shares the same identity.
    """

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt naming convention.
        del event

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        width = self.width()
        height = self.height()
        horizon_y = int(height * 0.45)
        vanishing_x = width / 2

        sky_gradient = QLinearGradient(0, 0, 0, height)
        sky_gradient.setColorAt(0.0, QColor("#050816"))
        sky_gradient.setColorAt(0.4, QColor("#1a1038"))
        sky_gradient.setColorAt(0.72, QColor("#2a124f"))
        sky_gradient.setColorAt(1.0, QColor("#120321"))
        painter.fillRect(self.rect(), sky_gradient)

        glow_gradient = QRadialGradient(QPointF(vanishing_x, horizon_y - 48), width * 0.34)
        glow_gradient.setColorAt(0.0, QColor(255, 111, 214, 150))
        glow_gradient.setColorAt(0.55, QColor(123, 92, 255, 85))
        glow_gradient.setColorAt(1.0, QColor(5, 8, 22, 0))
        painter.fillRect(self.rect(), glow_gradient)

        sun_gradient = QRadialGradient(QPointF(vanishing_x, horizon_y - 18), width * 0.1)
        sun_gradient.setColorAt(0.0, QColor("#ffe27a"))
        sun_gradient.setColorAt(0.45, QColor("#ff76d8"))
        sun_gradient.setColorAt(1.0, QColor(255, 118, 216, 0))
        painter.setBrush(sun_gradient)
        painter.setPen(QPen(QColor(255, 210, 245, 140), 1.4))
        painter.drawEllipse(QPointF(vanishing_x, horizon_y - 18), width * 0.1, width * 0.1)

        painter.setPen(QPen(QColor(210, 236, 255, 100), 1.2))
        for point in [
            QPointF(width * 0.12, height * 0.12),
            QPointF(width * 0.22, height * 0.2),
            QPointF(width * 0.82, height * 0.16),
            QPointF(width * 0.68, height * 0.1),
            QPointF(width * 0.9, height * 0.24),
            QPointF(width * 0.38, height * 0.08),
            QPointF(width * 0.56, height * 0.19),
        ]:
            painter.drawPoint(point)

        painter.setPen(QPen(QColor("#48e3ff"), 2.0))
        painter.drawLine(0, horizon_y, width, horizon_y)

        painter.setPen(QPen(QColor(255, 90, 200, 90), 1.0))
        for step in range(1, 10):
            y_position = horizon_y + int((height - horizon_y) * (step / 10) ** 1.7)
            painter.drawLine(0, y_position, width, y_position)

        for index in range(-8, 9):
            x_position = vanishing_x + index * width * 0.08
            painter.drawLine(QPointF(vanishing_x, horizon_y), QPointF(x_position, height))

        vignette_gradient = QRadialGradient(QRectF(0, 0, width, height).center(), width * 0.68)
        vignette_gradient.setColorAt(0.72, QColor(0, 0, 0, 0))
        vignette_gradient.setColorAt(1.0, QColor(0, 0, 0, 110))
        painter.fillRect(self.rect(), vignette_gradient)
