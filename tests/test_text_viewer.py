"""Tests for the run-file text viewer (§7.15 P1.6 + live follow).

The viewer is read-only, tail-truncates oversized files, and FOLLOWS
the file while open — a running calculation's OSZICAR/vasp.out stream
into the open dialog.
"""

from __future__ import annotations

from PySide6.QtGui import QTextCursor

from vaspen.ui.text_viewer import (
    FOLLOW_POLL_MS,
    PREVIEW_LIMIT_BYTES,
    TextViewerDialog,
)


def test_viewer_follows_file_changes(qtbot, tmp_path):
    f = tmp_path / "OSZICAR"
    f.write_text("step 1\n", encoding="utf-8")
    dlg = TextViewerDialog(f)
    qtbot.addWidget(dlg)
    assert "step 1" in dlg._text.toPlainText()

    f.write_text("step 1\nstep 2\n", encoding="utf-8")
    qtbot.waitUntil(
        lambda: "step 2" in dlg._text.toPlainText(),
        timeout=FOLLOW_POLL_MS * 3)


def test_viewer_tail_truncation(qtbot, tmp_path):
    f = tmp_path / "OUTCAR"
    content = b"OLD-HEAD\n" + b"x" * PREVIEW_LIMIT_BYTES + b"TAIL-END\n"
    f.write_bytes(content)
    dlg = TextViewerDialog(f)
    qtbot.addWidget(dlg)
    text = dlg._text.toPlainText()
    assert "TAIL-END" in text  # the interesting end is shown
    assert "OLD-HEAD" not in text
    assert "older content truncated" in text
    assert "showing last" in dlg._meta.text()


def test_viewer_read_error_is_shown(qtbot, tmp_path):
    f = tmp_path / "ghost.txt"
    dlg = TextViewerDialog(f)
    qtbot.addWidget(dlg)
    assert "read error" in dlg._text.toPlainText()
    f.write_text("arrived", encoding="utf-8")
    dlg._on_poll()
    assert dlg._text.toPlainText() == "arrived"


def test_viewer_pauses_while_reading_then_catches_up(qtbot, tmp_path):
    f = tmp_path / "vasp.out"
    f.write_bytes(b"previous output\n" * 200)
    dlg = TextViewerDialog(f, follow=True)
    qtbot.addWidget(dlg)
    dlg.show()
    qtbot.waitExposed(dlg)
    bar = dlg._text.verticalScrollBar()
    assert bar.value() == bar.maximum() > 0
    dlg.resize(640, 300)
    dlg._on_poll()
    assert dlg._follow.isChecked()
    assert bar.value() == bar.maximum()
    bar.setValue(10)
    # Even if a run truncates and rewrites the file, keep the reader
    # on exactly the same content until they explicitly resume.
    f.write_bytes(b"new output\n" * 210)
    dlg._on_poll()
    assert not dlg._follow.isChecked()
    assert not dlg._follow_timer.isActive()
    assert bar.value() == 10
    assert "previous" in dlg._text.toPlainText()
    dlg._follow.click()
    assert dlg._follow_timer.isActive()
    assert "previous" not in dlg._text.toPlainText()
    assert bar.value() == bar.maximum()
    dlg.close()
    assert not dlg._follow_timer.isActive()


def test_viewer_respects_selection_and_static_open(qtbot, tmp_path):
    f = tmp_path / "INCAR"
    f.write_bytes(b"ENCUT = 400\n")
    dlg = TextViewerDialog(f, follow=False)
    qtbot.addWidget(dlg)
    assert not dlg._follow_timer.isActive()
    f.write_bytes(b"ENCUT = 500\nISPIN = 2\n")
    dlg._on_poll()
    assert "400" in dlg._text.toPlainText()
    dlg._follow.click()
    cursor = dlg._text.textCursor()
    cursor.select(QTextCursor.SelectionType.Document)
    dlg._text.setTextCursor(cursor)
    f.write_bytes(b"ENCUT = 600\n")
    dlg._on_poll()
    assert "500" in dlg._text.textCursor().selectedText()
    assert not dlg._follow.isChecked()
    dlg._follow.click()
    assert "600" in dlg._text.toPlainText()


def test_viewer_catches_final_append_during_read(qtbot, tmp_path,
                                                 monkeypatch):
    import os

    f = tmp_path / "vasp.out"
    f.write_bytes(b"before\n")
    fstat = os.fstat

    def append_during_read(fd):
        st = fstat(fd)
        if st.st_ino == f.stat().st_ino:
            with f.open("ab") as writer:
                writer.write(b"final\n")
            monkeypatch.setattr(os, "fstat", fstat)
        return st

    monkeypatch.setattr(os, "fstat", append_during_read)
    dlg = TextViewerDialog(f)
    qtbot.addWidget(dlg)
    assert dlg._text.toPlainText() == "before\n"
    dlg._on_poll()
    assert dlg._text.toPlainText() == "before\nfinal\n"
    assert dlg._stamp == dlg._current_stamp()
