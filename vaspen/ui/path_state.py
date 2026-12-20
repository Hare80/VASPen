"""Small asynchronous existence checks for the desktop file lists."""

from __future__ import annotations

from functools import partial
from pathlib import Path

from PySide6.QtCore import QObject, QTimer, Signal

from vaspen.ui.background import LatestTask


def is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except (OSError, ValueError):
        return False


def _missing(paths, cancel):
    return {path for path in paths if not cancel.is_set() and not is_file(path)}


class FileAvailability(QObject):
    """Check only listed paths. Never block first paint on a disconnected disk."""

    changed = Signal(object)

    def __init__(self, parent):
        super().__init__(parent)
        self._task = LatestTask(self)
        self._task.completed.connect(self._receive)
        self._delay = QTimer(self)
        self._delay.setSingleShot(True)
        self._delay.timeout.connect(self._start)
        self._paths = ()
        self.missing = set()

    def check(self, paths):
        paths = tuple(dict.fromkeys(paths))
        self._task.cancel()
        self._delay.stop()
        self._paths = paths
        self.missing.intersection_update(paths)
        if paths:
            self._delay.start(25)

    def _start(self):
        self._task.start(partial(_missing, self._paths))

    def _receive(self, missing, error):
        if not error and missing is not None:
            self.missing = missing
            self.changed.emit(missing)
