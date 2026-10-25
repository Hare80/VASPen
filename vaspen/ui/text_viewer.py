"""Read-only text viewer for project run files (§7.15).

Shows the raw content of a run's text files (INCAR, KPOINTS, OSZICAR,
OUTCAR, vasp.out, …). While the dialog is open it FOLLOWS the file: a
1 s poll reloads on mtime/size change (a calculation's OSZICAR/vasp.out
stream as it runs), keeping the scroll pinned to the bottom when the
user was already there. Large files are previewed TAIL-only (the last
PREVIEW_LIMIT_BYTES) — for VASP outputs the interesting end is the
latest one; binary outputs (WAVECAR/CHGCAR) are meant to be listed,
never loaded wholesale. Nothing here interprets the content: VASP
outputs are displayed raw, exactly as on disk (settled boundary).
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QFont
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
)

#: Files larger than this are previewed tail-only.
PREVIEW_LIMIT_BYTES = 512 * 1024

#: Follow poll interval — VASP's own output cadence is far slower.
FOLLOW_POLL_MS = 1000


class TextViewerDialog(QDialog):
    """Read-only, self-updating preview of one file inside a run."""

    def __init__(self, path: str | Path,
                 parent: "QWidget | None" = None) -> None:
        super().__init__(parent)
        self._path = Path(path)
        self._stamp: tuple[int, int] | None = None  # (mtime_ns, size)

        self.setWindowTitle(
            f"{self._path.name} — {self._path.parent.name}")

        layout = QVBoxLayout(self)
        self._meta = QLabel("")
        layout.addWidget(self._meta)

        self._text = QPlainTextEdit(self)
        self._text.setReadOnly(True)
        font = QFont("Consolas")
        font.setStyleHint(QFont.StyleHint.Monospace)
        self._text.setFont(font)
        layout.addWidget(self._text, 1)

        bottom = QHBoxLayout()
        note = QLabel(self.tr(
            "Read-only — follows the file while it changes"))
        bottom.addWidget(note, 1)
        reveal = QPushButton(self.tr("Show in Explorer"))
        reveal.clicked.connect(self._reveal)
        bottom.addWidget(reveal)
        layout.addLayout(bottom)

        close = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        close.rejected.connect(self.reject)
        layout.addWidget(close)

        self._reload(initial=True)

        self._follow_timer = QTimer(self)
        self._follow_timer.setInterval(FOLLOW_POLL_MS)
        self._follow_timer.timeout.connect(self._on_poll)
        self._follow_timer.start()

    # -- content -----------------------------------------------------------

    def _current_stamp(self) -> tuple[int, int] | None:
        try:
            st = self._path.stat()
        except OSError:
            return None
        return (st.st_mtime_ns, st.st_size)

    def _read_tail(self) -> tuple[str, bool, int]:
        """(text, truncated, size) — the LAST preview window of the
        file; seeking straight to the tail never loads gigabytes."""
        try:
            size = self._path.stat().st_size
            with open(self._path, "rb") as handle:
                if size > PREVIEW_LIMIT_BYTES:
                    handle.seek(size - PREVIEW_LIMIT_BYTES)
                    data = handle.read(PREVIEW_LIMIT_BYTES)
                    return (data.decode("utf-8", errors="replace"),
                            True, size)
                data = handle.read(PREVIEW_LIMIT_BYTES)
                return (data.decode("utf-8", errors="replace"),
                        False, size)
        except OSError as exc:
            return (f"[read error: {exc}]", False, 0)

    def _reload(self, initial: bool = False) -> None:
        text, truncated, size = self._read_tail()
        self._stamp = self._current_stamp()
        self._meta.setText(
            f"{self._path}  ({size:,} bytes)" if not truncated else
            self.tr("{}  (showing last {} of {} bytes)").format(
                self._path, PREVIEW_LIMIT_BYTES, f"{size:,}"))
        if truncated:
            text = ("[…older content truncated — "
                    "showing the last {} bytes]\n\n").format(
                        PREVIEW_LIMIT_BYTES) + text
        # stick to the bottom when the user was already watching the
        # latest output (tail -f behaviour); otherwise keep their place
        bar = self._text.verticalScrollBar()
        at_bottom = bar.value() >= bar.maximum() - 4
        self._text.setPlainText(text)
        if at_bottom or initial:
            bar.setValue(bar.maximum())

    def _on_poll(self) -> None:
        if self._current_stamp() != self._stamp:
            self._reload()

    def _reveal(self) -> None:
        QDesktopServices.openUrl(
            QUrl.fromLocalFile(str(self._path.parent)))
