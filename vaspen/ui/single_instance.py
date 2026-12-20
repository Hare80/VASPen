"""Single-instance startup (§7.14, VESTA-style).

Launching VASPen again while it is running must not spawn a second
process or window: the new process hands its command-line file (if
any) to the running instance through a local named pipe
(``QLocalServer``/``QLocalSocket`` — per-user namespace, no token
needed) and exits. The running window then raises itself and opens
the file through the same ``_open_file`` path as File → Open.

This channel is independent of the MCP live bridge (§7.13) and works
even when the bridge is disabled in Settings.
"""

from __future__ import annotations

import json
import logging

from PySide6.QtCore import QObject, Signal
from PySide6.QtNetwork import QLocalServer, QLocalSocket

logger = logging.getLogger(__name__)

SERVER_NAME = "VASPen"
_CONNECT_TIMEOUT_MS = 300
_HANDOFF_TIMEOUT_MS = 800
_MAX_HANDOFF = 512 * 1024


def forward_to_running(filepath: str | None,
                       server_name: str | None = None) -> bool:
    """Hand ``filepath`` to the already-running VASPen, if any.

    Returns True when a running instance accepted the handoff (the
    caller should exit); False when no instance is running — the
    caller becomes the single instance.
    """
    sock = QLocalSocket()
    # resolved at CALL time — tests monkeypatch SERVER_NAME to a unique
    # name so a real VASPen running elsewhere cannot receive their
    # handoffs (Windows named pipes allow several listeners per name)
    sock.connectToServer(server_name or SERVER_NAME)
    if not sock.waitForConnected(_CONNECT_TIMEOUT_MS):
        # No running instance (or a stale pipe — the fresh listen in
        # the new process will clean it up on POSIX).
        sock.abort()
        return False
    payload = json.dumps({"path": filepath}) + "\n"
    sock.write(payload.encode("utf-8"))
    sock.flush()
    if sock.bytesToWrite():
        sock.waitForBytesWritten(_CONNECT_TIMEOUT_MS)
    # A successful local write can precede delivery to the other window.
    # Keep the pipe open for its receipt, including during first startup.
    # Older versions have no acknowledgement and still own the window.
    if not sock.canReadLine():
        sock.waitForReadyRead(_HANDOFF_TIMEOUT_MS)
    if not sock.canReadLine() or bytes(sock.readLine()) != b"ok\n":
        logger.debug("No handoff receipt from the existing window")
    sock.disconnectFromServer()
    if sock.state() != QLocalSocket.LocalSocketState.UnconnectedState:
        sock.waitForDisconnected(_CONNECT_TIMEOUT_MS)
    return True


class SingleInstanceServer(QObject):
    """Listens for second-launch handoffs on the named pipe."""

    #: a second launch arrived; path may be None (just raise the window)
    open_requested = Signal(object)

    def __init__(self, parent: QObject | None = None,
                 server_name: str | None = None) -> None:
        super().__init__(parent)
        # resolved at construction; None → the production name (call-time
        # lookup lets tests rebind the module constant hermetically)
        self._server_name = server_name or SERVER_NAME
        self._server = QLocalServer(self)

    @staticmethod
    def remove_stale_server() -> None:
        """Drop a POSIX socket node left behind by a crashed instance.

        Only call on the STARTUP path (we are the first instance) — on
        POSIX this unlinks the active socket node of a running
        instance, breaking its handoff channel (a no-op on Windows).
        """
        QLocalServer.removeServer(SERVER_NAME)

    def listen(self) -> bool:
        """Start listening; False when the name is taken (a second
        window inside the same process — degrade gracefully)."""
        if not self._server.listen(self._server_name):
            logger.warning("single-instance listen failed: %s",
                           self._server.errorString())
            return False
        self._server.newConnection.connect(self._on_new_connection)
        return True

    def stop(self) -> None:
        """Deterministically release the pipe (window close). Without
        this the name lingers until the QObject is actually destroyed,
        and on Windows a second server's connections can still land on
        the stale listener."""
        self._server.close()

    def _on_new_connection(self) -> None:
        while self._server.hasPendingConnections():
            sock = self._server.nextPendingConnection()
            sock.disconnected.connect(sock.deleteLater)
            sock.readyRead.connect(lambda s=sock: self._read(s))
            # The second launch may have written and disconnected before
            # this slot ran — buffered data does not re-trigger
            # readyRead, so read whatever is already there right now.
            if sock.bytesAvailable():
                self._read(sock)

    def _read(self, sock) -> None:
        if sock.property("delivered"):
            return
        if sock.bytesAvailable() > _MAX_HANDOFF:
            sock.abort()
            return
        # A path can span several readyRead signals. One launch sends
        # exactly one newline-terminated message.
        if not sock.canReadLine():
            return
        sock.setProperty("delivered", True)
        payload = bytes(sock.readLine())
        try:
            message = json.loads(payload.decode("utf-8"))
            filepath = message["path"]
            if filepath is not None and not isinstance(filepath, str):
                raise ValueError
        except (ValueError, KeyError, TypeError, RecursionError):
            logger.warning("single-instance payload unreadable")
            sock.disconnectFromServer()
            return
        if sock.state() == QLocalSocket.ConnectedState:
            sock.write(b"ok\n")
            sock.flush()
            sock.disconnectFromServer()
        self.open_requested.emit(filepath)
