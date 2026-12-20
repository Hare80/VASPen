"""Small application-drawn symbols. No system icon theme or symbol font required."""

from __future__ import annotations

from functools import lru_cache

from PySide6.QtCore import QByteArray, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QProxyStyle, QStyle

from vaspen.utils import theme

# All line work fits a 24-unit box, with round ends and at least a one-unit gutter.
_PATHS = {
    "database": "M3 6a9 3 0 1 0 18 0a9 3 0 1 0-18 0 M3 6v12a9 3 0 0 0 18 0V6 M3 12a9 3 0 0 0 18 0",
    "examples": "M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z",
    "search": "M10 3a7 7 0 1 0 .01 0 M15 15l6 6",
    "external": "M13 4h7v7 M20 4L10 14 M10 5H4v15h15v-6",
    "new": "M5 3h9l5 5v13H5z M14 3v6h5 M9 15h6 M12 12v6",
    "open": "M3 17V5h7l2 3h8v3 M3 20l3-9h16l-3 9z",
    "save": "M4 3h13l4 4v14H3V3z M8 3v6h8V3 M8 21v-7h8v7",
    "project": "M3 6h7l2 2h9v12H3z M3 10h18",
    "new-project": "M3 6h7l2 2h9v12H3z M9 14h6 M12 11v6",
    "task": "M10 3H5a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h11a2 2 0 0 0 2-2v-6 M7 10h3 M7 15h7 M17 3v8 M13 7h8",
    "run": "M5 5h14v14H5z M9 9h6 M9 13h4 M9 2v3 M15 2v3 M9 19v3 M15 19v3 M2 9h3 M2 15h3 M19 9h3 M19 15h3",
    "play": "M6 4l14 8-14 8z",
    "stop": "M5 5h14v14H5z",
    "check": "M4 12l5 5L20 6",
    "error": "M12 3a9 9 0 1 0 .01 0 M12 7v6 M12 16v.2",
    "log": "M4 4h16v16H4z M8 9l3 3-3 3 M13 15h3",
    "text": "M5 3h9l5 5v13H5z M14 3v6h5 M9 12h6 M9 16h6",
    "export": "M4 14v6h16v-6 M12 3v12 M7 10l5 5 5-5",
    "surface": "M2 8l10-5 10 5-10 5z M2 13l10 5 10-5 M2 17l10 5 10-5",
    "cell": "M3 7l9-5 9 5v10l-9 5-9-5z M3 7l9 5 9-5 M12 12v10",
    "wrap": "M8 3h8v18H8z M2 7h9 M8 4l3 3-3 3 M22 17h-9 M16 14l-3 3 3 3",
    "box": "M8 3H3v5 M16 3h5v5 M3 16v5h5 M21 16v5h-5 M12 8a4 4 0 1 0 .01 0",
    "vacuum": "M3 3h18 M3 21h18 M3 11h18 M3 14h18 M12 4v5 M9 7l3 2 3-2 M12 20v-4 M9 18l3-2 3 2",
    "symmetry": "M12 2v20 M8 6L2 12l6 6z M16 6l6 6-6 6z",
    "supercell": "M3 7l9-5 9 5v10l-9 5-9-5z M3 7l9 5 9-5 M12 12v10 M7.5 4.5l9 5v10 M16.5 4.5l-9 5v10 M3 12l9 5 9-5",
    "fit": "M9 4H4v5 M15 4h5v5 M4 15v5h5 M15 20h5v-5 M12 8a4 4 0 1 0 .01 0",
    "preferences": "M4 6h4m5 0h7 M4 18h8m5 0h3 M10.5 3.5a2.5 2.5 0 1 0 .01 0 M14.5 15.5a2.5 2.5 0 1 0 .01 0 M4 12h10m5 0h1 M16.5 9.5a2.5 2.5 0 1 0 .01 0",
    "select": "M5 3l15 9-7 1 4 6-3 2-4-7-4 5z",
    "add": "M10 5a7 7 0 1 0 6 10 M16 3v8 M12 7h8",
    "move": "M12 3v18 M3 12h18 M9 6l3-3 3 3 M9 18l3 3 3-3 M6 9l-3 3 3 3 M18 9l3 3-3 3",
    "rotate": "M20 10a8 8 0 1 0-2 8 M20 4v6h-6 M12 10a2 2 0 1 0 .01 0",
    "delete": "M4 6h16 M9 6V3h6v3 M6 6l1 15h10l1-15 M10 10v7 M14 10v7",
    "bond": "M6 15a3 3 0 1 0 .01 0 M18 3a3 3 0 1 0 .01 0 M8 16l8-8",
    "detect": "M5 14a3 3 0 1 0 .01 0 M18 12a3 3 0 1 0 .01 0 M10 3a3 3 0 1 0 .01 0 M6 14l3-5 M12 9l4 4 M8 16l7-1",
    "lock": "M5 10h14v11H5z M8 10V7a4 4 0 0 1 8 0v3 M12 14v3",
    "unlock": "M5 10h14v11H5z M8 10V7a4 4 0 0 1 8 0 M12 14v3",
    "distance": "M3 7v10 M21 7v10 M3 12h18 M7 9l-4 3 4 3 M17 9l4 3-4 3",
    "angle": "M21 18H3L15 4 M12 18a9 9 0 0 0-3-7",
    "dihedral": "M3 15l7-11 4 16 7-11 M3 15l11 5 M10 4l11 5",
    "undo": "M9 5l-6 6 6 6 M3 11h10q7 0 7 8",
    "redo": "M15 5l6 6-6 6 M21 11H11q-7 0-7 8",
    "reset": "M4 11a8 8 0 1 1 2 7 M4 5v6h6",
    "table": "M3 4h4v7h10V4h4v16H3z M3 15h18 M7 11v9 M12 11v9 M17 11v9",
    "close": "M5 5l14 14 M5 19L19 5",
    "float": "M4 9h11v11H4z M9 9V4h11v11h-5",
}
_INK = {
    "default": ("#374b65", "#d7e2f3"),
    "accent": ("#1462c5", "#79b9ff"),
    "positive": ("#087956", "#55d6ad"),
    "danger": ("#be3e48", "#ff8685"),
    "inverse": ("#ffffff", "#ffffff"),
    "muted": ("#677b92", "#a8b8cc"),
    "disabled": ("#97a4b5", "#727e92"),
}


@lru_cache(maxsize=256)
def _render(name: str, ink: str) -> QIcon:
    fill = ink if name in ("play", "stop") else "none"
    data = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" '
            f'width="24" height="24"><path d="{_PATHS[name]}" stroke="{ink}" '
            f'stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round" '
            f'fill="{fill}"/></svg>')
    renderer = QSvgRenderer(QByteArray(data.encode("ascii")))
    icon = QIcon()
    for size in (16, 18, 20, 24, 28, 32, 40, 48, 64):
        image = QPixmap(size, size)
        image.fill(Qt.transparent)
        painter = QPainter(image)
        renderer.render(painter)
        painter.end()
        icon.addPixmap(image)
    return icon


@lru_cache(maxsize=256)
def _icon(name: str, tone: str, dark: bool) -> QIcon:
    icon = QIcon(_render(name, _INK[tone][dark]))
    disabled = _render(name, _INK["disabled"][dark])
    for size in icon.availableSizes():
        icon.addPixmap(disabled.pixmap(size), QIcon.Disabled)
    return icon


def icon(name: str, tone: str = "default") -> QIcon:
    """Icons are cached per theme and have explicit disabled-state colors."""
    return _icon(name, tone, theme.is_dark())


def bind_icon(control, name: str, tone: str = "default") -> None:
    """Attach an icon to an action or button, including its live-theme binding."""
    control.setProperty("symbol", name)
    control.setProperty("symbolTone", tone)
    control.setIcon(icon(name, tone))


def refresh_icons(window) -> None:
    """Re-tint existing controls only when a theme actually changes."""
    from PySide6.QtGui import QAction
    from PySide6.QtWidgets import QAbstractButton

    for kind in (QAction, QAbstractButton):
        for control in window.findChildren(kind):
            name = control.property("symbol")
            if name:
                control.setIcon(icon(name, control.property("symbolTone")))


class WorkbenchStyle(QProxyStyle):
    """Use the same readable line weight on native dock title buttons."""

    def __init__(self):
        super().__init__("Fusion")

    def standardIcon(self, standardIcon, option=None, widget=None):
        if standardIcon in (QStyle.SP_DockWidgetCloseButton, QStyle.SP_TitleBarCloseButton):
            return icon("close")
        if standardIcon == QStyle.SP_TitleBarNormalButton:
            return icon("float")
        return super().standardIcon(standardIcon, option, widget)
