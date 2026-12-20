"""Release checks for startup order, icon states and display settings."""

from pathlib import Path
import os
import subprocess
import sys

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QPushButton

from vaspen.main import _icons_dir, _load_app_icon
from vaspen.ui.brand import BrandPanel
from vaspen.ui.icons import _PATHS, bind_icon, icon, refresh_icons
from vaspen.utils import theme


def test_bootstrap_does_not_load_science_stack():
    source = (
        "import sys; import vaspen.main; "
        "assert not {'numpy','scipy','ase','pymatgen','vaspen.ui.main_window'}"
        ".intersection(sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", source], capture_output=True,
        cwd=Path(__file__).resolve().parent.parent, timeout=30,
        env={**os.environ, "QT_QPA_PLATFORM": "offscreen"})
    assert result.returncode == 0, result.stderr.decode(errors="replace")


def test_branding_visible_during_actual_startup_phases(qtbot):
    screen = BrandPanel(startup=True)
    qtbot.addWidget(screen)
    assert screen.windowFlags() & Qt.FramelessWindowHint
    screen.setWindowIcon(_load_app_icon(_icons_dir()))
    screen.show()
    screen.stage()
    before = screen.accessibleDescription()
    assert before
    assert not screen.grab().isNull()
    screen.stage(workspace=True)
    assert screen.accessibleDescription() != before


def test_unreadable_size_recovers_from_fallback(qapp, tmp_path):
    (tmp_path / "app_16.png").write_bytes(b"bad data")
    (tmp_path / "app.png").write_bytes((_icons_dir() / "app.png").read_bytes())
    loaded = _load_app_icon(tmp_path)
    assert not loaded.isNull()
    assert not loaded.pixmap(20).isNull()


def test_every_control_icon_renders_in_both_themes_and_when_disabled(qapp):
    try:
        for name in theme.THEMES:
            theme.apply_theme(qapp, name)
            for key in _PATHS:
                for state in (QIcon.Normal, QIcon.Disabled):
                    bitmap = icon(key).pixmap(QSize(20, 20), 1.5, state).toImage()
                    assert bitmap.width() >= 30, key
                    assert any(bitmap.pixelColor(x, y).alpha() > 50
                               for x in range(bitmap.width())
                               for y in range(bitmap.height())), key
    finally:
        theme.apply_theme(qapp, "light")


def test_icon_contrast_switches_on_existing_buttons(qapp, qtbot):
    from PySide6.QtWidgets import QWidget
    parent = QWidget()
    qtbot.addWidget(parent)
    button = QPushButton(parent)
    try:
        theme.apply_theme(qapp, "light")
        bind_icon(button, "open")
        before = button.icon().pixmap(20).toImage()
        theme.apply_theme(qapp, "dark")
        refresh_icons(parent)
        assert button.icon().pixmap(20).toImage() != before
    finally:
        theme.apply_theme(qapp, "light")
