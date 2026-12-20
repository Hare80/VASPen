"""Local process status and a short, raw preview of the selected vasp.out."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QEvent, QSize, Qt, Signal
from PySide6.QtWidgets import (
    QHBoxLayout, QHeaderView, QLabel, QPlainTextEdit, QProgressBar, QPushButton,
    QSizePolicy, QSplitter, QTreeWidget, QTreeWidgetItem,
    QVBoxLayout, QWidget,
)

from vaspen.core.runner import STDOUT_NAME
from vaspen.ui.icons import bind_icon, icon
from vaspen.utils.theme import input_font


def elapsed_text(seconds: float) -> str:
    minutes, seconds = divmod(max(0, int(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


class JobPanel(QWidget):
    """One row per run directory in this session, including the last exit."""

    open_output = Signal(str)
    stop_requested = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._items: dict[Path, QTreeWidgetItem] = {}
        self._stamp = None
        row = QHBoxLayout(self)
        row.setContentsMargins(6, 4, 6, 6)
        split = QSplitter(Qt.Horizontal)
        split.setChildrenCollapsible(False)
        row.addWidget(split)
        self._list = QTreeWidget()
        self._list.setObjectName("localJobs")
        self._list.setRootIsDecorated(False)
        self._list.setColumnCount(3)
        self._list.setUniformRowHeights(True)
        header = self._list.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self._list.currentItemChanged.connect(self._selection_changed)
        self._list.itemDoubleClicked.connect(self._open)
        summary = QWidget()
        summary_layout = QVBoxLayout(summary)
        summary_layout.setContentsMargins(0, 0, 0, 0)
        summary_layout.setSpacing(0)
        summary_layout.addWidget(self._list)
        self._activity = QProgressBar()
        self._activity.setRange(0, 0)  # indeterminate, no convergence estimate
        self._activity.setTextVisible(False)
        self._activity.setFixedHeight(4)
        self._activity.hide()
        summary_layout.addWidget(self._activity)
        split.addWidget(summary)

        log = QWidget()
        layout = QVBoxLayout(log)
        layout.setContentsMargins(4, 0, 0, 0)
        layout.setSpacing(4)
        toolbar = QHBoxLayout()
        self._title = QLabel()
        self._title.setTextFormat(Qt.PlainText)
        self._title.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        toolbar.addWidget(self._title, 1)
        self._view = QPushButton()
        bind_icon(self._view, "log")
        self._view.clicked.connect(self._open)
        toolbar.addWidget(self._view)
        self._stop = QPushButton()
        bind_icon(self._stop, "stop", "danger")
        self._stop.clicked.connect(self._request_stop)
        toolbar.addWidget(self._stop)
        layout.addLayout(toolbar)
        self._tail = QPlainTextEdit()
        self._tail.setObjectName("jobOutput")
        self._tail.setReadOnly(True)
        self._tail.setLineWrapMode(QPlainTextEdit.NoWrap)
        self._tail.setFont(input_font())
        layout.addWidget(self._tail, 1)
        split.addWidget(log)
        split.setSizes([405, 825])
        self._retranslate()

    def sizeHint(self) -> QSize:
        return QSize(900, 170)

    def _current(self) -> dict:
        item = self._list.currentItem()
        return item.data(0, Qt.UserRole) if item else {}

    def _open(self) -> None:
        if info := self._current():
            self.open_output.emit(str(Path(info["run_dir"]) / STDOUT_NAME))

    def _request_stop(self) -> None:
        if info := self._current():
            self.stop_requested.emit(info["run_id"])

    def select(self, folder: Path) -> None:
        item = self._items.get(folder)
        if item is not None:
            self._list.setCurrentItem(item)
            self._list.scrollToItem(item)

    def forget(self, folder: Path) -> None:
        item = self._items.pop(folder, None)
        if item is not None:
            self._list.takeTopLevelItem(self._list.indexOfTopLevelItem(item))

    def update_job(self, info: dict, *, focus: bool = False,
                   project_name: str = "") -> None:
        folder = Path(info["run_dir"])
        item = self._items.get(folder)
        if item is None:
            item = QTreeWidgetItem([info["run_id"], "", ""])
            item.setToolTip(0, str(folder))
            self._items[folder] = item
            self._list.insertTopLevelItem(0, item)
        previous = item.data(0, Qt.UserRole) or {}
        if previous.get("pid") != info["pid"] and "returncode" in info and previous:
            return  # the next launch is already displayed
        if project_name:
            item.setText(0, f"{info['run_id']}   ·   {project_name}")
        item.setData(0, Qt.UserRole, info)
        self._render_row(item, info)
        if focus:
            self.select(folder)
        if self._list.currentItem() is item:
            self._render_output()
        if focus or "returncode" in info:
            self._activity.setVisible(any(
                "returncode" not in row.data(0, Qt.UserRole)
                for row in self._items.values()))

    def _render_row(self, item: QTreeWidgetItem, info: dict) -> None:
        if info.get("write_error"):
            status, symbol, tone = self.tr("Save failed"), "error", "danger"
        elif info.get("stopped"):
            status, symbol, tone = self.tr("Stopped"), "stop", "muted"
        elif "returncode" in info:
            if info["returncode"] == 0:
                status, symbol, tone = self.tr("Finished"), "check", "positive"
            else:
                status, symbol, tone = self.tr("Failed"), "error", "danger"
        elif info.get("stopping"):
            status, symbol, tone = self.tr("Stopping…"), "stop", "danger"
        else:
            status, symbol, tone = self.tr("Running"), "play", "positive"
        item.setText(1, status)
        item.setIcon(1, icon(symbol, tone))
        item.setToolTip(1, info.get("write_error") or status)
        item.setText(2, elapsed_text(info["elapsed_s"]))

    def _selection_changed(self) -> None:
        self._stamp = None
        self._render_output()

    def _render_output(self) -> None:
        info = self._current()
        finished = "returncode" in info
        self._stop.setEnabled(bool(info) and not finished and not info.get("stopping"))
        self._view.setEnabled(bool(info))
        if not info:
            self._title.setText("")
            self._tail.clear()
            self._tail.setPlaceholderText(
                self.tr("Select a run in the project and click Run Locally."))
            return
        path = Path(info["run_dir"]) / STDOUT_NAME
        command = info["command"]
        mode = self.tr("Serial")
        if len(command) > 1:
            mode = (self.tr("1 MPI rank") if info["nproc"] == 1 else
                    self.tr("{} MPI ranks").format(info["nproc"]))
        details = [STDOUT_NAME, Path(command[-1]).stem, mode, f"PID {info['pid']}"]
        if finished:
            details.insert(1, self.tr("Exit code {}").format(info["returncode"]))
        self._title.setText("   ·   ".join(details))
        self._title.setToolTip(f"{path}\n{self._title.text()}")
        self._tail.setPlaceholderText(
            self.tr("No output was written.") if finished else
            self.tr("Process started. Waiting for output from VASP…"))
        self._read_tail(path, finished)

    def _read_tail(self, path: Path, finished: bool) -> None:
        """Read at most 8 KiB on change. Never infer progress from the text."""
        try:
            st = path.stat()
            stamp = path, st.st_size, st.st_mtime_ns, finished
            if self._stamp == stamp:
                return
            with path.open("rb") as handle:
                handle.seek(max(0, st.st_size - 8192))
                raw = handle.read(8192)
            self._stamp = stamp
            text = raw.decode("utf-8", errors="replace").rstrip("\r\n")
        except OSError as exc:
            self._stamp = None
            text = str(exc)
        self._tail.setPlainText(text)
        bar = self._tail.verticalScrollBar()
        bar.setValue(bar.maximum())

    def changeEvent(self, event: QEvent) -> None:
        if event.type() == QEvent.Type.LanguageChange:
            self._retranslate()
        super().changeEvent(event)

    def _retranslate(self) -> None:
        self._list.setHeaderLabels(
            [self.tr("Run / Project"), self.tr("Status"), self.tr("Elapsed")])
        self._view.setText(self.tr("View Output"))
        self._stop.setText(self.tr("Stop Job"))
        self.refresh_icons()
        self._render_output()

    def refresh_icons(self) -> None:
        for item in self._items.values():
            self._render_row(item, item.data(0, Qt.UserRole))
