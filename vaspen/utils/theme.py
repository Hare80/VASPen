"""Application theming — light/dark via Fusion style + QPalette + QSS.

SETTLED POLICY (DEVELOPMENT.md §7.9): BOTH themes use the Qt "Fusion" style
with a QPalette and an app-level stylesheet (vaspen/resources/themes/
{light,dark}.qss) — the light theme deliberately approximates the
previous native Windows look. Switching is live (no restart): Settings
persists ``AppConfig.theme`` and MainWindow calls :func:`apply_theme`
afterwards.

The themes directory is resolved from this module's own ``__file__``:
the package layout is intact in frozen builds (only the entry script
``main.py`` is flattened to ``_internal/main.py``), so a ``__file__``-
relative path is correct in dev AND frozen — do not move it into
main.py.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtGui import QColor, QFont, QFontDatabase, QPalette

from vaspen.utils.logger import logger

#: Supported theme names (mirrored by the AppConfig.theme setter).
THEMES = ("light", "dark")

#: Currently applied theme; set by :func:`apply_theme`.
_current: str = "light"


def themes_dir() -> Path:
    """Directory holding light.qss / dark.qss (dev + frozen safe)."""
    return Path(__file__).parent.parent / "resources" / "themes"


def load_qss(name: str) -> str:
    """Read ``{name}.qss`` (UTF-8). A missing file logs a warning and
    degrades to an empty stylesheet — the app must never fail startup
    over a theme file."""
    path = themes_dir() / f"{name}.qss"
    try:
        return path.read_text("utf-8")
    except OSError as exc:
        logger.warning("Could not read theme stylesheet %s: %s", path, exc)
        return ""


def current_theme() -> str:
    """Name of the theme currently applied ("light" until first apply)."""
    return _current


def is_dark() -> bool:
    """Whether the currently applied theme is dark."""
    return _current == "dark"


def input_font() -> QFont:
    """Keep columns aligned in input previews and process output."""
    font = QFontDatabase.systemFont(QFontDatabase.FixedFont)
    font.setFamilies(["Cascadia Mono", "Consolas", "DejaVu Sans Mono", font.family()])
    font.setStyleHint(QFont.Monospace)
    return font


# ----------------------------------------------------------------------
# Palettes
# ----------------------------------------------------------------------

def _palette(
    window: str, base: str, text: str, button: str, button_text: str,
    highlight: str, border_mid: str, disabled: str, input_base: str,
    bright_text: str, light: str, dark: str, shadow: str,
) -> QPalette:
    """Build a Fusion palette. All three ColorGroups are set (the
    Disabled group is mandatory — Fusion otherwise renders disabled
    text at full contrast). Light…Shadow roles must be set per theme —
    Fusion draws scrollbars and bevel primitives from them, and their
    system fallback is light-theme-colored (white scrollbar grooves in
    the dark theme)."""
    pal = QPalette()
    roles = {
        QPalette.ColorRole.Window: window,
        QPalette.ColorRole.WindowText: text,
        QPalette.ColorRole.Base: base,
        QPalette.ColorRole.AlternateBase: button,
        QPalette.ColorRole.Text: text,
        QPalette.ColorRole.Button: button,
        QPalette.ColorRole.ButtonText: button_text,
        QPalette.ColorRole.BrightText: bright_text,
        QPalette.ColorRole.Highlight: highlight,
        QPalette.ColorRole.HighlightedText: "#ffffff",
        QPalette.ColorRole.Link: "#0066cc",
        QPalette.ColorRole.ToolTipBase: base,
        QPalette.ColorRole.ToolTipText: text,
        QPalette.ColorRole.PlaceholderText: disabled,
        QPalette.ColorRole.Mid: border_mid,
        QPalette.ColorRole.Light: light,
        QPalette.ColorRole.Midlight: button,  # between button and light
        QPalette.ColorRole.Dark: dark,
        QPalette.ColorRole.Shadow: shadow,
    }
    for role, color in roles.items():
        for group in (QPalette.ColorGroup.Active, QPalette.ColorGroup.Inactive,
                      QPalette.ColorGroup.Disabled):
            pal.setColor(group, role, QColor(color))
    # Input fields sit slightly apart from the panel base in dark mode.
    pal.setColor(QPalette.ColorGroup.Active, QPalette.ColorRole.Base,
                 QColor(input_base))
    pal.setColor(QPalette.ColorGroup.Inactive, QPalette.ColorRole.Base,
                 QColor(input_base))
    disabled_roles = {
        QPalette.ColorRole.Text: disabled,
        QPalette.ColorRole.ButtonText: disabled,
        QPalette.ColorRole.WindowText: disabled,
        QPalette.ColorRole.Highlight: button,
        QPalette.ColorRole.HighlightedText: disabled,
    }
    for role, color in disabled_roles.items():
        pal.setColor(QPalette.ColorGroup.Disabled, role, QColor(color))
    return pal


_PALETTES = {
    "light": _palette(
        window="#f3f6fa", base="#ffffff", text="#1e304b",
        button="#e9eff7", button_text="#1e304b", highlight="#1663c6",
        border_mid="#cbd6e5", disabled="#8191a7", input_base="#ffffff",
        bright_text="#c00000", light="#ffffff", dark="#a0a0a0",
        shadow="#808080",
    ),
    "dark": _palette(
        # Window matches the GL dark background default (#1e1e24).
        window="#1e1e24", base="#252931", text="#edf2fb",
        button="#2e343f", button_text="#edf2fb", highlight="#1c65ba",
        border_mid="#434e61", disabled="#8591a5", input_base="#191d25",
        bright_text="#ff5555", light="#3a3a46", dark="#16161c",
        shadow="#0d0d12",
    ),
}


def build_palette(name: str) -> QPalette:
    """QPalette for a theme name (validated by the caller)."""
    return QPalette(_PALETTES[name])


# ----------------------------------------------------------------------
# Application
# ----------------------------------------------------------------------

def apply_theme(app, theme_name: str) -> None:
    """Apply a theme app-wide (Fusion style + palette + stylesheet).

    Args:
        app: The QApplication.
        theme_name: "light" or "dark".

    Raises:
        ValueError: If theme_name is not in THEMES.
    """
    global _current
    if theme_name not in THEMES:
        raise ValueError(f"unknown theme {theme_name!r} (expected one of {THEMES})")
    # Order matters: setStyle resets the palette (Fusion initializes
    # its own), so style → palette → stylesheet.
    from vaspen.ui.icons import WorkbenchStyle

    _current = theme_name
    app.setStyle(WorkbenchStyle())
    app.setPalette(build_palette(theme_name))
    app.setStyleSheet(load_qss(theme_name))


def sync_background_for_theme(rs, theme_name: str):
    """Return render settings whose background matches the theme.

    When the background is still the OTHER theme's preset default
    (white ↔ #1e1e24 — i.e. the user never customized it), swap it to
    this theme's default so the GL viewport matches the chrome. A
    custom background is returned unchanged (same object).

    Lazy core import keeps utils free of a core dependency at module
    load time (same pattern as AppConfig.render_settings).
    """
    from vaspen.core.render_settings import (
        BACKGROUND_DARK,
        BACKGROUND_LIGHT,
        RenderSettings,
    )

    if tuple(rs.background_color) not in (BACKGROUND_LIGHT, BACKGROUND_DARK):
        return rs
    dark = theme_name == "dark"
    background = BACKGROUND_DARK if dark else BACKGROUND_LIGHT
    changes = {}
    if tuple(rs.background_color) != background:
        changes["background_color"] = background
    if not rs.background_gradient:
        # Old dark presets inherited the light preset's black lines.
        # Switch only those defaults, preserving any custom overlay colors.
        black = (0.0, 0.0, 0.0)
        for key, light_ink in (("cell_color", (0.57, 0.68, 0.82)),
                               ("measurement_color", (0.9, 0.94, 1.0))):
            previous, target = (black, light_ink) if dark else (light_ink, black)
            if tuple(getattr(rs, key)) == previous:
                changes[key] = target
    return RenderSettings.from_dict({**rs.to_dict(), **changes}) if changes else rs
