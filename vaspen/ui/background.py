"""Cancellable one-shot work for dialogs that may close before a reply."""

from __future__ import annotations

from threading import Event
from typing import Callable

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal, Slot


class _Delivery(QObject):
    arrived = Signal(int, object, str)


class _Task(QRunnable):
    def __init__(self, operation, delivery, serial: int, cancel: Event):
        super().__init__()
        self.operation = operation
        self.delivery = delivery
        self.serial = serial
        self.cancel = cancel

    def run(self) -> None:
        if self.cancel.is_set():
            return
        result, error = None, ""
        try:
            result = self.operation(self.cancel)
        except Exception as exc:
            # Never forward server bodies, access credentials, or raw exceptions.
            from vaspen.core.materials_project import MPError
            error = exc.args[0] if isinstance(exc, MPError) and exc.args else "unavailable"
        finally:
            self.operation = None
        if not self.cancel.is_set():
            self.delivery.arrived.emit(self.serial, result, error)


class LatestTask(QObject):
    """Only the latest result may change the dialog. All callbacks run on Qt's GUI thread."""

    completed = Signal(object, str)

    def __init__(self, parent: QObject):
        super().__init__(parent)
        self._delivery = _Delivery()
        self._delivery.arrived.connect(self._accept)
        self._cancel = Event()
        self._serial = 0

    def start(self, operation: Callable[[Event], object]) -> None:
        self.cancel()
        self._cancel = Event()
        task = _Task(operation, self._delivery, self._serial, self._cancel)
        QThreadPool.globalInstance().start(task)

    def cancel(self) -> None:
        self._cancel.set()
        self._serial += 1

    @Slot(int, object, str)
    def _accept(self, serial: int, data, error: str) -> None:
        if serial == self._serial:
            self.completed.emit(data, error)
