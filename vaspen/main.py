"""VASPen — Main entry point.

Launches the QApplication, main window, and event loop.
"""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path

from PySide6.QtCore import QLockFile, QStandardPaths, QTimer, QTranslator
from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QIcon, QPixmap

from vaspen import __version__
from vaspen.icon_sizes import APP_ICON_SIZES
from vaspen.ui import single_instance
from vaspen.ui.brand import BrandPanel
from vaspen.utils.config import AppConfig
from vaspen.utils.logger import logger, setup_logger
from vaspen.utils.theme import apply_theme

#: Windows taskbar identity — deliberately NOT versioned, so taskbar
#: grouping stays stable across upgrades. Must be set BEFORE the first
#: window is created (Explorer binds the taskbar button to the host
#: process — python.exe in dev mode — when the first window is shown;
#: setting it afterwards was the "icon sometimes displays, sometimes
#: doesn't" bug).
WINDOWS_APP_USER_MODEL_ID = "VASPen"


def _icons_dir() -> Path:
    """Icons directory, valid in dev and in the frozen app.

    PyInstaller onedir flattens the entry script to ``_internal/
    main.py`` while the bundled data keeps the package layout
    (``_internal/vaspen/resources``) — so a ``__file__``-relative
    path is wrong when frozen; use the extraction dir instead.
    Nuitka never sets ``sys._MEIPASS`` — detect its ``__compiled__``
    marker and resolve next to the executable (build.py's
    ``--include-data-dir`` puts the data at ``<dist>/vaspen/resources``).
    """
    if getattr(sys, "_MEIPASS", None):
        return Path(sys._MEIPASS) / "vaspen" / "resources" / "icons"
    if "__compiled__" in globals():
        return Path(sys.argv[0]).resolve().parent / "vaspen" / "resources" / "icons"
    return Path(__file__).parent / "resources" / "icons"


def _load_app_icon(icons_dir: Path) -> QIcon:
    """Use the same native sizes for the EXE, startup and main windows."""
    # Prefer a single file read at startup. The separately packaged PNGs
    # also work on Qt builds without an ICO plugin.
    packed = icons_dir / "app.ico"
    bundled = QIcon()
    if packed.is_file():
        bundled = QIcon(str(packed))
        sizes = {s.width() for s in bundled.availableSizes() if s.width() == s.height()}
        if sizes.issuperset(APP_ICON_SIZES) and not bundled.pixmap(16, 16).isNull():
            return bundled
    icon = QIcon()
    # addFile() defers decoding, so even a broken image can masquerade
    # as an available size. Validate each pixmap before offering it to Qt.
    for size in APP_ICON_SIZES:
        path = icons_dir / f"app_{size}.png"
        if path.exists():
            pixmap = QPixmap(str(path))
            if pixmap.width() == pixmap.height() == size:
                icon.addPixmap(pixmap)
            else:
                logger.warning("Invalid icon size: %s", path.name)
    if icon.isNull():
        fallback = QPixmap(str(icons_dir / "app.png"))
        if not fallback.isNull():
            icon.addPixmap(fallback)
    if icon.isNull() and bundled.availableSizes():
        return bundled
    if icon.isNull():
        logger.warning("No usable application icon found. Using the system default.")
    return icon


def _set_windows_app_id() -> None:
    """Bind the taskbar identity before any window is created."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        setter = ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID
        setter.argtypes = [ctypes.c_wchar_p]
        setter.restype = ctypes.c_long
        result = setter(WINDOWS_APP_USER_MODEL_ID)
        if result:
            logger.warning("AppUserModelID failed (HRESULT %s)", result)
    except Exception as exc:
        logger.warning(
            "SetCurrentProcessExplicitAppUserModelID failed: %s", exc)


def _claim_instance(app, filepath):
    """Publish the local listener before loading the scientific stack.

    Windows allows several servers with the same pipe name. Protect the
    brief probe/listen interval so rapid launches still use one window.
    """
    location = QStandardPaths.writableLocation(QStandardPaths.AppLocalDataLocation)
    lock = None
    if location:
        folder = Path(location)
        try:
            folder.mkdir(parents=True, exist_ok=True)
            lock = QLockFile(str(folder / "startup.lock"))
            if not lock.tryLock(1500):
                logger.warning("Startup lock unavailable, probing existing window")
        except OSError:
            logger.warning("Startup lock directory unavailable")
    try:
        if single_instance.forward_to_running(filepath):
            return None
        single_instance.SingleInstanceServer.remove_stale_server()
        server = single_instance.SingleInstanceServer(app)
        server.listen()
        return server
    finally:
        if lock and lock.isLocked():
            lock.unlock()


def _prepare_file_readers() -> None:
    """Warm common ASE readers after the first paint, without opening user files."""
    try:
        # Loading these modules also imports the shared ASE/SciPy IO stack.
        # Qt objects and the structure model stay strictly on the main thread.
        import ase.io.vasp  # noqa: F401
        import ase.io.cif  # noqa: F401
        import ase.io.extxyz  # noqa: F401
    except ImportError:
        # The normal file-open path reports format-specific failures.
        logger.debug("Optional reader warmup unavailable", exc_info=True)


def main() -> int:
    """Application entry point.

    Returns:
        0 on normal exit, non-zero on error.
    """
    # Bind the process before Qt can create even a hidden helper window.
    _set_windows_app_id()
    app = QApplication(sys.argv)
    app.setApplicationName("VASPen")
    app.setApplicationVersion(__version__)
    app.setOrganizationName("VASPen")
    app.setOrganizationDomain("vaspen.dev")

    # --- Logger ---
    # A windowed exe has no stderr — StreamHandler(None) writes
    # nowhere and diagnostics (icon/AUMID failures) become
    # unrecoverable. Log to a file under LOCALAPPDATA when frozen.
    log_file = None
    if getattr(sys, "_MEIPASS", None) is not None or "__compiled__" in globals():
        log_dir = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "VASPen"
        try:
            log_dir.mkdir(parents=True, exist_ok=True)
            log_file = log_dir / "vaspen.log"
        except OSError:
            log_file = None
    logger = setup_logger(log_file=log_file)

    cli_filepath = sys.argv[1] if len(sys.argv) > 1 else None
    server = _claim_instance(app, cli_filepath)
    if server is None:
        return 0
    pending = []
    queue_open = pending.append
    server.open_requested.connect(queue_open)

    # --- Icon (set before show; Qt propagates it to the HWND itself) ---
    icons_dir = _icons_dir()
    icon = _load_app_icon(icons_dir)
    app.setWindowIcon(icon)

    # --- Theme (Fusion + QSS; switchable live from Settings) ---
    config = AppConfig()
    apply_theme(app, config.theme)

    lang = config.language
    translator = QTranslator(app)
    if translator.load(str(icons_dir.parent / "i18n" / f"vaspen_{lang}.qm")):
        app.installTranslator(translator)
    splash = BrandPanel(startup=True)
    splash.setWindowIcon(icon)
    splash.show()
    try:
        splash.stage()
        logger.info("VASPen startup screen shown")
        from vaspen.ui.main_window import MainWindow

        splash.stage(workspace=True)
        server.open_requested.disconnect(queue_open)
        window = MainWindow(instance_server=server, translator=translator)
        window.setWindowIcon(icon)
        window.show()
    finally:
        splash.close()
        splash.deleteLater()

    # Open a file passed on the command line (e.g. double-click file association)
    if cli_filepath is not None:
        filepath = cli_filepath
        if Path(filepath).exists():
            window._open_file(filepath)
            logger.info("Processed command-line structure")
        else:
            logger.warning("Command-line file not found")
    for path in pending:
        window._on_second_instance_open(path)
    if cli_filepath is None and not any(pending):
        warmup = threading.Thread(target=_prepare_file_readers, name="vaspen-io")
        QTimer.singleShot(0, warmup.start)

    logger.info("VASPen started (lang=%s)", lang)

    # --- Event Loop ---
    exit_code = app.exec()

    # --- Cleanup ---
    logger.info("VASPen exiting (code=%d)", exit_code)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
