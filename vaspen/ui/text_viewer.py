"""Read-only text viewer for project run files (§7.15).

Shows the raw content of a run's text files (INCAR, KPOINTS, OSZICAR,
OUTCAR, vasp.out, …). While the dialog is open it FOLLOWS the file: a
1 s poll reloads on mtime/size change (a calculation's OSZICAR/vasp.out
stream as it runs). Scrolling up or selecting text pauses the preview
so a rolling file cannot evict the lines being read. Large files show
only the last PREVIEW_LIMIT_BYTES. Binary outputs (WAVECAR/CHGCAR) are
meant to be listed, never loaded wholesale. VASP outputs are displayed
raw without interpreting their content.
"""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import QEvent, Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QTextCursor
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from vaspen.utils.theme import input_font

#: Files larger than this are previewed tail-only.
PREVIEW_LIMIT_BYTES = 512 * 1024

#: Follow poll interval — VASP's own output cadence is far slower.
FOLLOW_POLL_MS = 1000


class TextViewerDialog(QDialog):
    """Read-only, self-updating preview of one file inside a run."""

    def __init__(self, path: str | Path,
                 parent: QWidget | None = None, *, follow: bool = True) -> None:
        super().__init__(parent)
        self._path = Path(path)
        self._stamp: tuple[int, int, int] | None = None
        self._error = ""

        # Non-modal previews have the main window as their parent.
        # Closing one must release its document and polling timer.
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle(
            f"{self._path.name} — {self._path.parent.name}")
        self.resize(840, 540)

        layout = QVBoxLayout(self)
        self._meta = QLabel("")
        self._meta.setTextFormat(Qt.TextFormat.PlainText)
        self._meta.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse)
        self._meta.setSizePolicy(QSizePolicy.Policy.Ignored,
                                 QSizePolicy.Policy.Preferred)
        self._meta.setWordWrap(True)
        self._meta.setToolTip(str(self._path))
        layout.addWidget(self._meta)

        self._text = QPlainTextEdit(self)
        self._text.setReadOnly(True)
        self._text.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self._text.setFont(input_font())
        layout.addWidget(self._text, 1)

        bottom = QHBoxLayout()
        self._follow = QCheckBox()
        self._follow.setChecked(follow)
        self._follow.toggled.connect(self._set_follow)
        bottom.addWidget(self._follow)
        bottom.addStretch(1)
        self._reveal_button = QPushButton()
        self._reveal_button.clicked.connect(self._reveal)
        bottom.addWidget(self._reveal_button)
        self._close_button = QPushButton()
        self._close_button.setDefault(True)
        self._close_button.clicked.connect(self.reject)
        bottom.addWidget(self._close_button)
        layout.addLayout(bottom)

        self._follow_timer = QTimer(self)
        self._follow_timer.setInterval(FOLLOW_POLL_MS)
        self._follow_timer.timeout.connect(self._on_poll)
        self.finished.connect(self._follow_timer.stop)
        # Shrinking the window or revealing a horizontal scrollbar
        # changes the vertical range without a user scrolling up.
        self._text.verticalScrollBar().rangeChanged.connect(self._scroll_to_end)
        self._retranslate()
        self._reload()
        if follow:
            self._follow_timer.start()

    # -- content -----------------------------------------------------------

    def _current_stamp(self) -> tuple[int, int, int] | None:
        try:
            st = self._path.stat()
        except OSError:
            return None
        return st.st_mtime_ns, st.st_size, st.st_ino

    def _reload(self) -> None:
        """Read a bounded snapshot, including when the writer is busy."""
        try:
            with self._path.open("rb") as handle:
                # Stamp the open file BEFORE reading. A last write or
                # replacement during the read must trigger another poll.
                st = os.fstat(handle.fileno())
                self._stamp = st.st_mtime_ns, st.st_size, st.st_ino
                length = min(st.st_size, PREVIEW_LIMIT_BYTES)
                handle.seek(st.st_size - length)
                data = handle.read(length)
            self._error = ""
            text = data.decode("utf-8", errors="replace")
        except OSError as exc:
            self._stamp = None
            self._error = str(exc)
            text = ""
        self._update_meta()
        horizontal = self._text.horizontalScrollBar()
        left = horizontal.value()
        self._text.setPlainText(self._notice() + text)
        horizontal.setValue(left)
        self._scroll_to_end()

    def _notice(self) -> str:
        if self._error:
            return self.tr("[read error: {}]").format(self._error)
        if self._stamp and self._stamp[1] > PREVIEW_LIMIT_BYTES:
            return self.tr("[…older content truncated]") + "\n\n"
        return ""

    def _update_meta(self) -> None:
        if self._stamp is None:
            self._meta.setText(str(self._path))
            return
        size = self._stamp[1]
        if size > PREVIEW_LIMIT_BYTES:
            self._meta.setText(self.tr("{}  (showing last {} of {} bytes)")
                               .format(self._path, f"{PREVIEW_LIMIT_BYTES:,}",
                                       f"{size:,}"))
        else:
            self._meta.setText(self.tr("{}  ({} bytes)").format(
                self._path, f"{size:,}"))

    def _scroll_to_end(self) -> None:
        if self._follow.isChecked() and not self._text.textCursor().hasSelection():
            bar = self._text.verticalScrollBar()
            bar.setValue(bar.maximum())

    def _on_poll(self) -> None:
        if not self._follow.isChecked():
            return
        bar = self._text.verticalScrollBar()
        if bar.value() < bar.maximum() or self._text.textCursor().hasSelection():
            self._follow.setChecked(False)
            return
        if self._current_stamp() != self._stamp:
            self._reload()

    def _set_follow(self, follow: bool) -> None:
        if not follow:
            self._follow_timer.stop()
            return
        cursor = self._text.textCursor()
        cursor.clearSelection()
        self._text.setTextCursor(cursor)
        self._scroll_to_end()
        self._on_poll()
        self._follow_timer.start()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._follow.isChecked():
            self._scroll_to_end()
            self._follow_timer.start()

    def hideEvent(self, event) -> None:
        self._follow_timer.stop()
        super().hideEvent(event)

    def changeEvent(self, event) -> None:
        if event.type() == QEvent.Type.LanguageChange:
            self._retranslate()
        super().changeEvent(event)

    def _retranslate(self) -> None:
        self._follow.setText(self.tr("Follow latest output"))
        self._follow.setToolTip(self.tr(
            "Read-only — follows the file while it changes"))
        self._reveal_button.setText(self.tr("Show in Explorer"))
        self._close_button.setText(self.tr("Close"))
        self._update_meta()
        if self._error:
            self._text.setPlainText(self._notice())
        elif self._notice():
            # Preserve the paused document and its selection.
            cursor = QTextCursor(self._text.document())
            cursor.select(QTextCursor.SelectionType.BlockUnderCursor)
            cursor.insertText(self._notice().rstrip())

    def _reveal(self) -> None:
        QDesktopServices.openUrl(
            QUrl.fromLocalFile(str(self._path.parent)))
