"""Qt-only artwork shared by the startup window and the welcome page."""

from __future__ import annotations

from PySide6.QtCore import QEvent, QPointF, QRect, QRectF, Qt
from PySide6.QtGui import (
    QColor, QFont, QFontMetrics, QLinearGradient, QPainter, QPainterPath,
    QPen, QRadialGradient,
)
from PySide6.QtWidgets import QApplication, QLabel

from vaspen import __version__


def _lattice(p: QPainter, width: int, height: int) -> None:
    """Projected crystal lattice. Vector lines keep the startup asset DPI-independent."""
    p.save()
    p.translate(width - min(175, width * 0.22), height / 2)
    scale = min(height / 178, width / 610)
    p.scale(scale, scale)
    a, b, c = QPointF(66, -24), QPointF(46, 35), QPointF(0, -67)
    for j in range(-2, 3):
        for i in range(-3, 4):
            for k in range(-2, 3):
                at = i * a + j * b + k * c
                if abs(at.x()) > 245 or abs(at.y()) > 158:
                    continue
                depth = 1.0 if -1 <= j <= 1 else 0.32
                for direction in (a, b, c):
                    p.setPen(QPen(QColor(151, 214, 255, int(102 * depth)), 1.35))
                    p.drawLine(at, at + direction)
                p.setPen(Qt.NoPen)
                warm = i == j == k == 0
                r = (10 if warm else 5 if (i + j + k) % 2 else 7) * (0.6 + depth * 0.4)
                glow = QRadialGradient(at, 3.6 * r)
                glow.setColorAt(0, QColor("#abfbb03b" if warm else "#8947caff"))
                glow.setColorAt(1, QColor(54, 161, 253, 0))
                p.setBrush(glow)
                p.drawEllipse(at, 3.6 * r, 3.6 * r)
                sphere = QRadialGradient(at, r, at - QPointF(0.34 * r, 0.4 * r))
                sphere.setColorAt(0, QColor("#ffffff"))
                sphere.setColorAt(0.47, QColor("#ffdb80" if warm else "#8ae4ff"))
                sphere.setColorAt(1, QColor("#fb850e" if warm else "#2079db"))
                p.setBrush(sphere)
                p.drawEllipse(at, r, r)
    p.restore()


class BrandPanel(QLabel):
    """Compact wordmark, using the original uncropped application icon."""

    def __init__(self, parent=None, *, startup: bool = False):
        super().__init__("VASPen", parent)
        self._startup = startup
        self._stage = ""
        self.setAccessibleName("VASPen " + __version__)
        self.setMinimumHeight(132)
        if startup:
            self.setWindowFlags(Qt.SplashScreen | Qt.FramelessWindowHint)
            self.setWindowTitle("VASPen")
            self.setFixedSize(544, 214)
            screen = self.screen()
            if screen:
                area = screen.availableGeometry()
                self.move(area.center() - self.rect().center())

    def stage(self, *, workspace: bool = False) -> None:
        self._stage = (self.tr("Preparing the workspace…") if workspace
                       else self.tr("Loading structure tools…"))
        self.setAccessibleDescription(self._stage)
        self.update()
        # Make each real startup phase visible before its imports begin.
        QApplication.processEvents()

    def changeEvent(self, event: QEvent) -> None:
        if event.type() == QEvent.LanguageChange:
            self.update()
        super().changeEvent(event)

    def paintEvent(self, event) -> None:
        width, height = self.width(), self.height()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        panel = QPainterPath()
        radius = 0 if self._startup else 12
        panel.addRoundedRect(QRectF(self.rect()), radius, radius)
        p.setClipPath(panel)
        bg = QLinearGradient(0, height, width, 0)
        bg.setColorAt(0, QColor("#0c1c39"))
        bg.setColorAt(0.62, QColor("#143e78"))
        bg.setColorAt(1, QColor("#0853ad"))
        p.fillPath(panel, bg)
        _lattice(p, width, height)
        fade = QLinearGradient(0, 0, width, 0)
        fade.setColorAt(0, QColor("#0d203e"))
        fade.setColorAt(0.43, QColor("#102d55"))
        fade.setColorAt(0.78, QColor("#00102d55"))
        p.fillPath(panel, fade)
        x = 28
        top = (height - (118 if self._startup else 76)) // 2
        self.windowIcon().paint(p, QRect(x - 12, top - 12, 78, 78))
        wordmark = QFont(self.font())
        wordmark.setPixelSize(32)
        wordmark.setWeight(QFont.DemiBold)
        p.setFont(wordmark)
        p.setPen(QColor("#ffffff"))
        p.drawText(QRect(x + 68, top, 158, 52), Qt.AlignVCenter, "VASPen")
        body = QFont(self.font())
        body.setPixelSize(14)
        p.setFont(body)
        p.setPen(QColor("#b9d9fb"))
        version_x = x + 80 + QFontMetrics(wordmark).horizontalAdvance("VASPen")
        p.drawText(QRect(version_x, top + 3, 110, 52), Qt.AlignVCenter, "v" + __version__)
        caption = self.tr("Structure modeling and VASP calculations")
        p.setPen(QColor("#e2efff"))
        p.drawText(QRect(x, top + 57, width - 2*x, 24), Qt.AlignVCenter, caption)
        if self._startup:
            p.setPen(QColor("#a6cfff"))
            p.drawText(QRect(x, height - 47, width-2*x, 22), Qt.AlignVCenter, self._stage)
        p.end()
