"""Tests for the run-file text viewer (§7.15 P1.6 + live follow).

The viewer is read-only, tail-truncates oversized files, and FOLLOWS
the file while open — a running calculation's OSZICAR/vasp.out stream
into the open dialog.
"""

from __future__ import annotations

import pytest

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
    f.write_text("OLD-HEAD\n", encoding="utf-8")
    with open(f, "ab") as handle:
        handle.write(b"TAIL-END\n")
        handle.seek(0, 2)
        filler = (PREVIEW_LIMIT_BYTES + 1024) - f.stat().st_size
        # grow past the limit with the marker kept LAST: rewrite simply
    # simpler deterministic body: build oversized content in memory
    content = "x" * (PREVIEW_LIMIT_BYTES + 4096) + "TAIL-END\n"
    f.write_text(content, encoding="utf-8")
    dlg = TextViewerDialog(f)
    qtbot.addWidget(dlg)
    text = dlg._text.toPlainText()
    assert "TAIL-END" in text  # the interesting end is shown
    assert "older content truncated" in text
    assert "showing last" in dlg._meta.text()


def test_viewer_read_error_is_shown(qtbot, tmp_path):
    dlg = TextViewerDialog(tmp_path / "ghost.txt")
    qtbot.addWidget(dlg)
    assert "read error" in dlg._text.toPlainText()
