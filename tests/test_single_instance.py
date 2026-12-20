"""Tests for single-instance startup (§7.14, VESTA-style).

A second launch forwards its CLI file to the running window through a
QLocalServer named pipe and exits — no second process or window.
"""

import json
import subprocess
import sys
import time

import pytest
from ase.build import bulk
from PySide6.QtCore import QCoreApplication
from PySide6.QtNetwork import QLocalSocket
from PySide6.QtWidgets import QMessageBox

from vaspen.ui.main_window import MainWindow
from vaspen.ui import single_instance
from vaspen.ui.single_instance import SingleInstanceServer


@pytest.fixture(autouse=True)
def hermetic_pipe_name(monkeypatch):
    """Rebind the pipe name per test — a real VASPen running on this
    machine hosts the default name and would otherwise receive the
    test handoffs (Windows allows several listeners per name)."""
    import uuid as _uuid
    import vaspen.ui.single_instance as si
    monkeypatch.setattr(si, "SERVER_NAME",
                        f"VASPen-test-{_uuid.uuid4().hex[:8]}")


@pytest.fixture
def window(qtbot):
    w = MainWindow()
    qtbot.addWidget(w)
    return w


def _forward(filepath):
    """Use a true second process. Blocking Qt pipe calls in a Python
    worker can starve the same interpreter's GUI callbacks on Windows."""
    code = (
        "import json, sys\n"
        "from PySide6.QtCore import QCoreApplication\n"
        "from vaspen.ui.single_instance import forward_to_running\n"
        "app = QCoreApplication([])\n"
        "sys.exit(0 if forward_to_running(json.loads(sys.argv[2]), sys.argv[1]) else 2)"
    )
    assert single_instance.SERVER_NAME.startswith("VASPen-test-")
    client = subprocess.Popen(
        [sys.executable, "-c", code, single_instance.SERVER_NAME, json.dumps(filepath)],
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        deadline = time.monotonic() + 12
        while client.poll() is None:
            QCoreApplication.processEvents()
            time.sleep(.005)
            assert time.monotonic() < deadline, "Second launch did not return"
        QCoreApplication.processEvents()
        assert client.returncode in (0, 2)
        return client.returncode == 0
    finally:
        if client.poll() is None:
            client.kill()
            client.wait(timeout=5)


def test_forward_without_running_instance_returns_false(tmp_path):
    # The per-test pipe name has no listener — the connect must fail
    # and report "we are the first instance".
    assert _forward(str(tmp_path / "whatever.vasp")) is False
    assert _forward(None) is False


def test_forward_hands_file_to_running_window(window, tmp_path, qtbot):
    f = tmp_path / "forwarded.vasp"
    bulk("Si", "diamond", a=5.43, cubic=True).write(f, format="vasp")
    assert _forward(str(f)) is True
    qtbot.waitUntil(lambda: window._structure.filepath == str(f), timeout=3000)
    assert window._structure.n_atoms == 8
    assert window._structure.filepath == str(f)


def test_forward_without_file_only_raises(window, qtbot):
    """A bare second launch raises the window and loads nothing."""
    with qtbot.waitSignal(window._single_instance.open_requested, timeout=3000):
        assert _forward(None) is True
    assert window._structure.n_atoms == 0  # nothing loaded


def test_second_server_same_name_does_not_crash(window):
    """Two servers on one name: POSIX rejects the second listen;
    Windows named pipes allow multiple instances — single-instance-ness
    comes from the main() guard, not from pipe exclusivity."""
    second = SingleInstanceServer(window)
    assert second.listen() in (True, False)
    # Windows named pipes allow several listeners on one name and a
    # new connection may land on ANY of them — close the extra one so
    # later forwards still reach the window's own server.
    second._server.close()
    # the window and its own server keep working either way
    assert _forward(None) is True


def test_forwarded_nonexistent_path_ignored(window, tmp_path, monkeypatch, qtbot):
    """A second launch with a nonexistent file just raises the window;
    the running window shows the standard open-failure box (the user
    is at the keyboard) and loads nothing."""
    asked = []
    monkeypatch.setattr(
        "vaspen.ui.main_window.QMessageBox.critical",
        staticmethod(lambda *a, **k: asked.append(True) or QMessageBox.Ok))
    # the window's own single-instance server delivers
    assert _forward(str(tmp_path / "nope.vasp")) is True
    qtbot.waitUntil(lambda: bool(asked), timeout=3000)
    assert window._structure.n_atoms == 0
    assert asked  # standard open-failure feedback


def test_partial_handoff_waits_for_complete_message(qtbot):
    server = SingleInstanceServer()
    assert server.listen()
    requested = []
    server.open_requested.connect(requested.append)
    client = QLocalSocket()
    try:
        client.connectToServer(server._server_name)
        assert client.waitForConnected(500)
        payload = json.dumps({"path": "硅.vasp"}, ensure_ascii=False).encode("utf-8")
        client.write(payload[:11])
        client.flush()
        qtbot.waitUntil(lambda: bool(server._server.findChildren(QLocalSocket)))
        assert not requested
        client.write(payload[11:] + b"\n")
        client.flush()
        qtbot.waitUntil(lambda: client.canReadLine())
        assert bytes(client.readLine()) == b"ok\n"
        assert requested == ["硅.vasp"]
    finally:
        client.abort()
        server.stop()
