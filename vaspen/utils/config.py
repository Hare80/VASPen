"""Application configuration via QSettings.

Persists user preferences (window geometry, recent files, language,
pseudopotential library path, default INCAR overrides, etc.).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import QSettings


class AppConfig:
    """Singleton wrapper around QSettings for VASPen preferences.

    Usage:
        config = AppConfig()
        config.set("language", "zh")
        lang = config.get("language", "en")
    """

    _instance: AppConfig | None = None

    def __new__(cls) -> AppConfig:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._settings = QSettings("VASPen", "VASPen")
        return cls._instance

    def qt_settings(self) -> QSettings:
        """The underlying QSettings. Widgets persisting state (dialog
        geometry etc.) MUST go through here instead of constructing
        QSettings directly — the test suite rebinds this singleton to
        an isolated org/app pair (conftest isolated_config), so direct
        construction would write the developer's real registry."""
        return self._settings

    # ------------------------------------------------------------------
    # Generic get / set
    # ------------------------------------------------------------------

    def get(self, key: str, default: Any = None) -> Any:
        """Read a setting value."""
        return self._settings.value(key, default)

    def set(self, key: str, value: Any) -> None:
        """Write a setting value."""
        self._settings.setValue(key, value)

    def remove(self, key: str) -> None:
        """Remove a setting."""
        self._settings.remove(key)

    def sync(self) -> None:
        """Flush pending writes to disk."""
        self._settings.sync()

    # ------------------------------------------------------------------
    # Convenience accessors
    # ------------------------------------------------------------------

    @property
    def language(self) -> str:
        return self.get("language", "en")

    @language.setter
    def language(self, value: str) -> None:
        self.set("language", value)

    @property
    def theme(self) -> str:
        """UI theme name ("light" / "dark" — see vaspen.utils.theme).

        Corrupt stored values fall back to the default (light). The
        literal tuple keeps this module free of QtGui imports (the
        theme module imports Qt).
        """
        value = self.get("theme", "light")
        return value if value in ("light", "dark") else "light"

    @theme.setter
    def theme(self, value: str) -> None:
        self.set("theme", value if value in ("light", "dark") else "light")

    @property
    def potcar_library_path(self) -> str:
        return self.get("potcar_library_path", "")

    @potcar_library_path.setter
    def potcar_library_path(self, value: str) -> None:
        self.set("potcar_library_path", value)

    @property
    def vasp_home(self) -> str:
        """Local VASP installation root (contains bin/) — never
        hardcoded; the user sets it in Preferences (Local Execution)."""
        return self.get("vasp_home", "")

    @vasp_home.setter
    def vasp_home(self, value: str) -> None:
        self.set("vasp_home", value)

    @property
    def vasp_executable(self) -> str:
        value = self.get("vasp_executable", "vasp_std")
        return value if value in ("vasp_std", "vasp_gam",
                                  "vasp_ncl") else "vasp_std"

    @vasp_executable.setter
    def vasp_executable(self, value: str) -> None:
        self.set("vasp_executable", value)

    @property
    def vasp_nproc(self) -> int:
        """MPI ranks for local runs."""
        try:
            return min(256, max(1, int(self.get("vasp_nproc", 4))))
        except (TypeError, ValueError):
            return 4

    @vasp_nproc.setter
    def vasp_nproc(self, value: int) -> None:
        self.set("vasp_nproc", min(256, max(1, int(value))))

    @property
    def wrap_padding(self) -> float:
        """Remembered vacuum padding for the periodic-wrap dialog (Angstrom).

        Corrupt stored values fall back to the documented default (5 Å).
        """
        try:
            return float(self.get("periodic_wrap_padding", 5.0))
        except (TypeError, ValueError):
            return 5.0

    @wrap_padding.setter
    def wrap_padding(self, value: float) -> None:
        self.set("periodic_wrap_padding", float(value))

    @property
    def remember_wrap_padding(self) -> bool:
        """Whether the wrap dialog should default to the remembered padding."""
        # QSettings on Windows returns bools as the string "false" —
        # bool("false") is True, so compare the string form.
        return str(self.get("remember_wrap_padding", False)).lower() in ("true", "1")

    @remember_wrap_padding.setter
    def remember_wrap_padding(self, value: bool) -> None:
        self.set("remember_wrap_padding", bool(value))

    @property
    def rebox_vacuum(self) -> float:
        """Remembered vacuum for the Re-box Slab dialog (Angstrom).

        Corrupt stored values fall back to the documented default (15 Å).
        """
        try:
            return float(self.get("rebox_vacuum", 15.0))
        except (TypeError, ValueError):
            return 15.0

    @rebox_vacuum.setter
    def rebox_vacuum(self, value: float) -> None:
        self.set("rebox_vacuum", float(value))

    @property
    def remember_rebox(self) -> bool:
        """Whether the rebox dialog should default to the remembered vacuum."""
        # QSettings on Windows returns bools as the string "false" —
        # bool("false") is True, so compare the string form.
        return str(self.get("remember_rebox", False)).lower() in ("true", "1")

    @remember_rebox.setter
    def remember_rebox(self, value: bool) -> None:
        self.set("remember_rebox", bool(value))

    @property
    def poscar_coords_direct(self) -> bool:
        """Whether VASP structures are saved in fractional (Direct) coordinates.

        Default True — fractional is the VASP convention (official
        CONTCAR files are Direct). Cartesian is written when False.
        """
        # QSettings on Windows returns bools as the string "false" —
        # bool("false") is True, so compare the string form.
        return str(self.get("poscar_coords_direct", True)).lower() in ("true", "1")

    @poscar_coords_direct.setter
    def poscar_coords_direct(self, value: bool) -> None:
        self.set("poscar_coords_direct", bool(value))

    @property
    def mcp_allow_run_python(self) -> bool:
        """Whether the MCP server's run_python tool may execute code.

        Default True — the server runs locally with the user's own
        privileges, the same trust level the AI client already has for
        file access (settled 2026-10-02). Cautious users can disable it
        in the Settings dialog.
        """
        # QSettings on Windows returns bools as the string "false" —
        # bool("false") is True, so compare the string form.
        return str(self.get("mcp_allow_run_python", True)).lower() in ("true", "1")

    @mcp_allow_run_python.setter
    def mcp_allow_run_python(self, value: bool) -> None:
        self.set("mcp_allow_run_python", bool(value))

    @property
    def mcp_live_bridge(self) -> bool:
        """Whether the GUI hosts the MCP live bridge (AI tools act on
        the window's open structure). Default True — loopback-only with
        a per-session token (settled 2026-10-02); disable in Settings.
        """
        # QSettings on Windows returns bools as the string "false" —
        # bool("false") is True, so compare the string form.
        return str(self.get("mcp_live_bridge", True)).lower() in ("true", "1")

    @mcp_live_bridge.setter
    def mcp_live_bridge(self, value: bool) -> None:
        self.set("mcp_live_bridge", bool(value))

    @property
    def bridge_port(self) -> int:
        """Live-bridge port the GUI last bound (0 = none published)."""
        try:
            return int(self.get("bridge_port", 0))
        except (TypeError, ValueError):
            return 0

    @bridge_port.setter
    def bridge_port(self, value: int) -> None:
        self.set("bridge_port", int(value))

    @property
    def bridge_token(self) -> str:
        """Per-session bridge token (empty = none published)."""
        return str(self.get("bridge_token", "") or "")

    @bridge_token.setter
    def bridge_token(self, value: str) -> None:
        self.set("bridge_token", str(value))

    @property
    def recent_files(self) -> list[str]:
        return self.get("recent_files", []) or []

    @recent_files.setter
    def recent_files(self, files: list[str]) -> None:
        self.set("recent_files", files[-10:])  # keep last 10

    @property
    def recent_projects(self) -> list[str]:
        return self.get("recent_projects", []) or []

    @recent_projects.setter
    def recent_projects(self, paths: list[str]) -> None:
        self.set("recent_projects", paths[-8:])  # keep last 8

    def add_recent_project(self, directory: str | Path) -> None:
        """Add a project folder to the recents (deduplicated, max 8)."""
        paths = self.recent_projects
        entry = str(Path(directory).resolve())
        if entry in paths:
            paths.remove(entry)
        paths.insert(0, entry)
        self.recent_projects = paths

    def add_recent_file(self, filepath: str | Path) -> None:
        """Add a file to the recent-files list (deduplicates, max 10)."""
        files = self.recent_files
        path_str = str(Path(filepath).resolve())
        if path_str in files:
            files.remove(path_str)
        files.insert(0, path_str)
        self.recent_files = files

    @property
    def default_calc_type(self) -> str:
        return self.get("default_calc_type", "scf")

    @default_calc_type.setter
    def default_calc_type(self, value: str) -> None:
        self.set("default_calc_type", value)

    @property
    def window_geometry(self) -> bytes | None:
        return self.get("window_geometry")

    @window_geometry.setter
    def window_geometry(self, value: bytes) -> None:
        self.set("window_geometry", value)

    @property
    def window_state(self) -> bytes | None:
        return self.get("window_state")

    @window_state.setter
    def window_state(self, value: bytes) -> None:
        self.set("window_state", value)

    @property
    def last_directory(self) -> str:
        return self.get("last_directory", str(Path.home()))

    @last_directory.setter
    def last_directory(self, value: str) -> None:
        self.set("last_directory", value)

    @property
    def render_settings(self):
        """Persisted 3D render settings (JSON string under QSettings).

        Corrupt or missing JSON falls back to defaults. Lazy import
        keeps utils free of a core dependency at module load time.
        """
        import json

        from vaspen.core.render_settings import RenderSettings

        raw = self.get("render_settings", "")
        if not raw:
            return RenderSettings.default()
        try:
            return RenderSettings.from_dict(json.loads(str(raw)))
        except (ValueError, TypeError):
            return RenderSettings.default()

    @render_settings.setter
    def render_settings(self, value) -> None:
        import json

        self.set("render_settings", json.dumps(value.to_dict()))
