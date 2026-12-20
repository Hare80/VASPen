"""Build script for creating Windows executables.

Usage:
    python scripts/build.py              # PyInstaller (quick dev build)
    python scripts/build.py --smoke      # PyInstaller + launch smoke test
    python scripts/build.py --with-mcp   # also build the vaspen-mcp CLI exe
    python scripts/build.py --nuitka     # Nuitka (optimized, release)
"""

import importlib.util
import os
import shutil
import stat
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).parent.parent
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(ROOT))  # use this checkout's catalog parser
RESOURCES = ROOT / "vaspen" / "resources"
BUILD_DIR = ROOT / "build"
DIST_APP = ROOT / "dist" / "VASPen"
DIST_MCP = ROOT / "dist" / "vaspen-mcp"

#: Files copied into dist/VASPen/ after the build so the release zip is
#: self-contained (MIT requires the license text alongside the binary;
#: the guides make the zip self-documenting).
BUNDLED_DOCS = [
    "LICENSE",
    "README.md",
    "CHANGELOG.md",
    "docs/user-guide-en.md",
    "docs/user-guide-zh.md",
    *(f"docs/media/{name}-{lang}.png"
      for name in ("home", "workspace", "calculation", "launch", "monitor", "examples", "mp",
                   "cut", "rebox", "box")
      for lang in ("zh", "en")),
]

SMOKE_TIMEOUT_S = 90

# Runtime assets only. In particular neither the source icon artwork
# nor any local pseudopotential library belongs in a release.
PUBLIC_RESOURCES = (
    "icons/app.ico",
    "icons/app.png",
    *(f"icons/app_{size}.png" for size in (16, 24, 32, 48, 64, 128, 256)),
    "i18n/vaspen_en.qm", "i18n/vaspen_zh.qm",
    "themes/light.qss", "themes/dark.qss",
)


def _read_version() -> str:
    """Read ``__version__`` from vaspen/__init__.py — the single source
    of truth (the file is a docstring + constant, safe to exec)."""
    spec = importlib.util.spec_from_file_location(
        "vaspen_pkg", ROOT / "vaspen" / "__init__.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.__version__


def version_tuple(version: str) -> tuple[int, int, int, int]:
    """Split "0.3.0" → (0, 3, 0, 0); tolerates pre-release suffixes
    ("0.3.0.dev0" → (0, 3, 0, 0))."""
    parts: list[int] = []
    for part in version.split("."):
        digits = ""
        for ch in part:
            if ch.isdigit():
                digits += ch
            else:
                break
        parts.append(int(digits) if digits else 0)
    return tuple((parts + [0, 0, 0, 0])[:4])  # type: ignore[return-value]


def _write_version_file(version: str, internal_name: str = "VASPen",
                        description: str | None = None,
                        filename: str = "version_info.txt") -> Path:
    """Render the Windows VERSIONINFO from ``__version__``.

    Generated at build time into build/ (gitignored) — no second
    hand-maintained version file to drift out of sync.
    """
    if description is None:
        description = ("VASPen - GUI for VASP first-principles "
                       "calculations")
    BUILD_DIR.mkdir(exist_ok=True)
    path = BUILD_DIR / filename
    path.write_text(
        f"""VSVersionInfo(
  ffi=FixedFileInfo(
    filevers={version_tuple(version)},
    prodvers={version_tuple(version)},
    mask=0x3f,
    flags=0x0,
    OS=0x40004,
    fileType=0x1,
    subtype=0x0,
    date=(0, 0)
  ),
  kids=[
    StringFileInfo(
      [
        StringTable(
          '040904B0',
          [
            StringStruct('CompanyName', 'Hare80'),
            StringStruct('FileDescription', '{description}'),
            StringStruct('FileVersion', '{version}'),
            StringStruct('InternalName', '{internal_name}'),
            StringStruct('OriginalFilename', '{internal_name}.exe'),
            StringStruct('ProductName', 'VASPen'),
            StringStruct('ProductVersion', '{version}'),
            StringStruct('LegalCopyright', 'Copyright (c) 2026 Hare80, MIT License')
          ]
        )
      ]
    ),
    VarFileInfo([VarStruct('Translation', [1033, 1200])])
  ]
)
""",
        encoding="utf-8",
    )
    return path


def build_pyinstaller(smoke: bool = False, with_mcp: bool = False) -> None:
    """Build with PyInstaller — fast, good for development. The release
    pipeline (version resource, bundled docs/examples, zip, smoke test)
    runs here too; ``with_mcp`` adds the headless vaspen-mcp console
    exe (bundled into the same release zip)."""
    # --add-data takes "source<os.pathsep>dest" (';' on Windows, ':' on Linux).
    # Dest "vaspen/resources" mirrors the source layout so the frozen code
    # finds i18n/icons next to the package (Path(__file__).parent).
    resources = _resource_files()
    icon = RESOURCES / "icons" / "app.ico"
    version = _read_version()
    version_file = _write_version_file(version)
    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--name", "VASPen",
        "--windowed",
        "--onedir",
        "--distpath", str(DIST_APP.parent),
        "--workpath", str(BUILD_DIR),
        # Rebuild in place: overwrite the previous dist/VASPen instead of
        # aborting with "output directory is not empty".
        "--noconfirm",
        "--icon", str(icon),
        # Windows file-version resource, generated from vaspen/__init__.py.
        "--version-file", str(version_file),
        # Keep the generated VASPen.spec inside build/ (it is gitignored
        # either way — this keeps the repo root tidy).
        "--specpath", str(BUILD_DIR),
        *(arg for src in resources for arg in (
            "--add-data", f"{src}{os.pathsep}{src.parent.relative_to(ROOT)}")),
        # ASE's format plugins (extxyz/vasp/cif/…) are imported lazily via
        # the format registry — PyInstaller's static analysis cannot see
        # them, and the exe fails with "No module named 'ase.io.extxyz'".
        # Collect all ase.io submodules (plus ase.geometry, also lazy).
        "--collect-submodules", "ase.io",
        "--collect-submodules", "ase.geometry",
        # ASE and pymatgen load data files at runtime (ase/spacegroup/
        # spacegroup.dat for CIF symmetry, ase/collections/*.json for the
        # molecule builder, pymatgen's periodic_table.json etc.) — static
        # analysis misses them and the exe fails with "No such file or
        # directory". The ASE hook skips the package's test fixtures.
        "--additional-hooks-dir", str(ROOT / "scripts" / "hooks"),
        "--collect-data", "pymatgen",
        str(ROOT / "vaspen" / "main.py"),
    ]
    print("Building GUI with PyInstaller")
    subprocess.run(cmd, cwd=ROOT, check=True)

    if with_mcp:
        _build_mcp_server(version)
    _bundle_release_files()
    zip_path = _make_zip(version, with_mcp=with_mcp)
    _verify_dist(zip_path, with_mcp=with_mcp)
    if smoke:
        _smoke_test()
        if with_mcp:
            _smoke_mcp_server(version)


def _build_mcp_server(version: str) -> None:
    """Build the headless vaspen-mcp console exe (second PyInstaller
    onedir — no sharing with the GUI bundle; opt-in via --with-mcp so
    the default release zip stays lean).

    The core layer the MCP tools reuse needs the same lazy-import
    collections as the GUI (ase.io format plugins, ase/pymatgen data);
    the mcp SDK and its mcp_types sibling import plugins lazily too.
    """
    import importlib.util as _ilu
    if _ilu.find_spec("mcp") is None:
        raise SystemExit(
            "the mcp SDK is not installed in this environment — run "
            '`pip install "mcp>=2.2"` first (build.py --with-mcp)')
    version_file = _write_version_file(
        version, internal_name="vaspen-mcp",
        description="VASPen MCP server - headless VASPen tools for "
                    "AI clients",
        filename="version_info_mcp.txt")
    icon = RESOURCES / "icons" / "app.ico"
    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--name", "vaspen-mcp",
        # console exe: stdout/stderr work, --version smoke relies on it
        "--console",
        "--onedir",
        "--distpath", str(DIST_MCP.parent),
        "--workpath", str(BUILD_DIR),
        "--noconfirm",
        "--icon", str(icon),
        "--version-file", str(version_file),
        "--specpath", str(BUILD_DIR),
        # mcp.cli exits at import when typer (the mcp[cli] extra) is
        # absent, which aborts a whole-package --collect-submodules mcp.
        # Collect only the server-side trees; the client/CLI trees are
        # not needed by a stdio server.
        "--collect-submodules", "mcp.server",
        "--collect-submodules", "mcp.shared",
        "--collect-submodules", "mcp_types",
        "--collect-submodules", "vaspen.mcp_server",
        "--collect-submodules", "ase.io",
        "--collect-submodules", "ase.geometry",
        "--collect-all", "spglib",
        "--additional-hooks-dir", str(ROOT / "scripts" / "hooks"),
        "--collect-data", "pymatgen",
        str(ROOT / "vaspen" / "mcp_server" / "__main__.py"),
    ]
    print("Building MCP server with PyInstaller")
    subprocess.run(cmd, cwd=ROOT, check=True)


def build_nuitka() -> None:
    """Build with Nuitka — compiles to C, better performance and code protection."""
    resources = _resource_files()
    icon = RESOURCES / "icons" / "app.ico"
    cmd = [
        sys.executable, "-m", "nuitka",
        "--standalone",
        "--windows-console-mode=disable",
        "--enable-plugin=pyside6",
        "--windows-icon-from-ico", str(icon),
        # Dest mirrors the PyInstaller layout (vaspen/resources next to
        # the module) — the code resolves resources via __file__.
        *(f"--include-data-files={src}={src.relative_to(ROOT)}"
          for src in resources),
        f"--output-dir={ROOT / 'dist'}",
        str(ROOT / "vaspen" / "main.py"),
    ]
    print("Building GUI with Nuitka")
    subprocess.run(cmd, cwd=ROOT, check=True)
    print("Build complete → dist/main.dist/")


def _head_files(root: Path, directory: str) -> dict[Path, str]:
    """Regular files and their exact blob IDs. Never fall back to the index."""
    try:
        listing = subprocess.run(
            ["git", "ls-tree", "-rz", "--full-name", "HEAD", "--", directory],
            cwd=root, capture_output=True, check=True).stdout
        files = {}
        for record in listing.split(b"\0"):
            if not record:
                continue
            metadata, name = record.split(b"\t", 1)
            mode, kind, oid = metadata.split()
            if kind != b"blob" or mode not in (b"100644", b"100755"):
                continue  # Includes neither links (120000) nor submodules.
            rel = name.decode("utf-8")
            if not rel.startswith(directory + "/"):
                continue  # e.g. an exported source tree inside another repo
            if any(p in ("", ".", "..") or "\\" in p or ":" in p
                   for p in rel.split("/")):
                continue
            files[root / rel] = oid.decode("ascii")
        return files
    except (OSError, subprocess.CalledProcessError, ValueError):
        return {}


def _read_blob(root: Path, oid: str) -> bytes | None:
    try:
        return subprocess.run(
            ["git", "cat-file", "blob", oid],
            cwd=root, capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None


def _reject_links(root: Path, path: Path) -> None:
    """Reject symlinks and Windows reparse points, including parent dirs."""
    current = root
    for part in path.relative_to(root).parts:
        current /= part
        try:
            info = current.lstat()
        except FileNotFoundError:
            return
        if (stat.S_ISLNK(info.st_mode) or
                getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            raise SystemExit("Release files and directories cannot be links.")


def _resource_files() -> list[Path]:
    """Only known, committed runtime assets may be passed to a packager."""
    tracked = _head_files(ROOT, "vaspen/resources")
    files = []
    for name in PUBLIC_RESOURCES:
        src = RESOURCES / name
        _reject_links(ROOT, src)
        if src not in tracked or not src.is_file():
            raise SystemExit(f"Cannot verify required resource against HEAD: {name}")
        # Themes and translations are rebuilt in the working tree.
        # Images must still be the published artwork.
        if name.startswith("icons/") and src.read_bytes() != _read_blob(ROOT, tracked[src]):
            raise SystemExit(f"Icon does not match HEAD: {name}")
        files.append(src)
    return files


def _example_blobs(root: Path) -> dict[Path, str]:
    """Package only catalogued, committed structures and their lesson guides."""
    from vaspen.core.examples import parse_catalog

    tracked = _head_files(root, "examples")
    directory = root / "examples"
    manifest = directory / "catalog.json"
    if manifest not in tracked:
        return {}
    raw = _read_blob(root, tracked[manifest])
    if raw is None:
        return {}
    catalog = parse_catalog(raw.decode("utf-8"))
    allowed = {manifest, directory / "README.md", directory / "README.zh-CN.md"}
    for item in catalog:
        for path in (item.path, item.final):
            if path:
                src = directory / path
                if src not in tracked:
                    raise SystemExit("Missing or linked file in the committed example catalog.")
                allowed.add(src)
        if item.final:
            allowed.add((directory / item.path).parent.parent / "README.md")
    return {path: oid for path, oid in tracked.items() if path in allowed}


def _tracked_examples(root: Path | None = None) -> list[Path]:
    """Paths of eligible examples in HEAD. Unverifiable means no examples."""
    return list(_example_blobs(root or ROOT))


def _bundle_release_files() -> None:
    """Include the current guides and a clean snapshot of public examples."""
    examples = DIST_APP / "examples"
    _reject_links(DIST_APP.parent.parent, examples)
    for rel in BUNDLED_DOCS:
        src = ROOT / rel
        dst = DIST_APP / rel
        _reject_links(ROOT, src)
        _reject_links(DIST_APP, dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    if "docs/user-guide-en.md" in BUNDLED_DOCS:
        if __package__:
            from .manual import render_guides
        else:
            from manual import render_guides
        render_guides(DIST_APP / "docs", _read_version())
    if examples.exists():
        # An incremental build may have leftover, no-longer-public examples.
        if examples.resolve() != DIST_APP.resolve() / "examples":
            raise SystemExit("Unexpected release examples directory.")
        shutil.rmtree(examples)
    examples.mkdir(parents=True)
    for src, oid in _example_blobs(ROOT).items():
        data = _read_blob(ROOT, oid)
        if data is None:
            raise SystemExit("A committed example could not be read.")
        dst = DIST_APP / src.relative_to(ROOT)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)


def _make_zip(version: str, with_mcp: bool = False) -> Path:
    """Zip dist/VASPen → dist/VASPen-v<version>-win64.zip with a single
    top-level VASPen/ folder (safe "Extract here" behavior). With
    ``with_mcp`` the vaspen-mcp onedir is appended inside the same
    VASPen/ folder (VASPen/vaspen-mcp/) — one zip, one top level."""
    zip_base = DIST_APP.parent / f"VASPen-v{version}-win64"
    stale = Path(str(zip_base) + ".zip")
    if stale.exists():
        stale.unlink()
    zip_path = Path(shutil.make_archive(
        str(zip_base), "zip",
        root_dir=str(DIST_APP.parent), base_dir="VASPen"))
    if with_mcp:
        with zipfile.ZipFile(zip_path, "a",
                             compression=zipfile.ZIP_DEFLATED) as zf:
            for file in sorted(DIST_MCP.rglob("*")):
                if file.is_file():
                    arc = Path("VASPen") / "vaspen-mcp" / \
                        file.relative_to(DIST_MCP)
                    zf.write(file, str(arc))
    print(f"Release zip → {zip_path.name}")
    return zip_path


def _verify_dist(zip_path: Path, with_mcp: bool = False) -> None:
    """Hard-fail if the dist is missing a key piece — silent breakage
    here ships a broken release."""
    internal = DIST_APP / "_internal"
    expected = [
        DIST_APP / "VASPen.exe",
        internal / "vaspen" / "resources" / "i18n" / "vaspen_en.qm",
        internal / "vaspen" / "resources" / "i18n" / "vaspen_zh.qm",
        internal / "vaspen" / "resources" / "themes" / "light.qss",
        internal / "vaspen" / "resources" / "themes" / "dark.qss",
        internal / "vaspen" / "resources" / "icons" / "app.ico",
        DIST_APP / "docs" / "user-guide-en.html",
        DIST_APP / "docs" / "user-guide-zh.html",
        DIST_APP / "examples" / "catalog.json",
        DIST_APP / "examples" / "01-basics" / "C_diamond.vasp",
        # QtNetwork ships the QLocalServer/QLocalSocket the single-
        # instance (§7.14) and live-bridge (§7.13) features need.
        internal / "PySide6" / "Qt6Network.dll",
        internal / "PySide6" / "plugins" / "tls" / "qschannelbackend.dll",
        DIST_APP / "LICENSE",
        zip_path,
    ]
    if with_mcp:
        # Pure-Python packages (mcp, vaspen.*) live inside the PYZ
        # archive, not as _internal dirs — the collect-data trees below
        # are the on-disk proxies; the module import chain is proven by
        # the --selftest smoke.
        mcp_internal = DIST_MCP / "_internal"
        expected += [
            DIST_MCP / "vaspen-mcp.exe",
            mcp_internal / "ase",
            mcp_internal / "pymatgen",
            mcp_internal / "spglib",
        ]
    missing = [p for p in expected if not p.exists()]
    if missing:
        raise SystemExit(
            "Build verification failed — missing:\n  "
            + "\n  ".join(str(p) for p in missing))
    bundle_mb = sum(f.stat().st_size for f in DIST_APP.rglob("*")
                    if f.is_file()) / 1e6
    if with_mcp:
        bundle_mb += sum(f.stat().st_size for f in DIST_MCP.rglob("*")
                         if f.is_file()) / 1e6
    print(f"Verified dist: {bundle_mb:.0f} MB bundle, "
          f"zip {zip_path.stat().st_size / 1e6:.0f} MB")


def _frozen_log_path() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA", "") or Path.home())
    return base / "VASPen" / "vaspen.log"


def _smoke_test() -> None:
    """Wait for the startup marker and stop only the test's own process."""
    exe = DIST_APP / "VASPen.exe"
    running = subprocess.run(
        ["tasklist", "/FI", "IMAGENAME eq VASPen.exe", "/NH"],
        capture_output=True, text=True, errors="replace", check=True)
    if "VASPen.exe" in running.stdout:
        raise SystemExit(
            "VASPen.exe is already running — close it before --smoke "
            "(the test never kills a live session).")
    log_path = _frozen_log_path()
    log_size = log_path.stat().st_size if log_path.exists() else 0

    proc = subprocess.Popen([str(exe)])
    try:
        deadline = time.time() + SMOKE_TIMEOUT_S
        while time.time() < deadline:
            if proc.poll() is not None:
                raise SystemExit(
                    f"VASPen.exe exited early with code {proc.returncode}")
            if log_path.is_file():
                with log_path.open("rb") as log:
                    log.seek(log_size)
                    if b"VASPen started (" in log.read():
                        break
            time.sleep(1)
        else:
            raise SystemExit(
                f"No startup log within {SMOKE_TIMEOUT_S}s")
    finally:
        if proc.poll() is None:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                           capture_output=True, timeout=15)
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            raise SystemExit("VASPen.exe did not terminate after taskkill")

    print("Smoke test OK")


MCP_SMOKE_TIMEOUT_S = 60


def _smoke_mcp_server(version: str) -> None:
    """Console-exe smoke: ``vaspen-mcp.exe --selftest`` must import the
    full tool surface (SDK + core + every tool module — a missing
    frozen submodule fails here) and exit 0. A stdio server has no
    window, so the GUI log-growth check does not apply."""
    exe = DIST_MCP / "vaspen-mcp.exe"
    try:
        proc = subprocess.run(
            [str(exe), "--selftest"], capture_output=True, text=True,
            timeout=MCP_SMOKE_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        raise SystemExit("vaspen-mcp.exe --selftest timed out")
    if proc.returncode != 0 or "selftest OK" not in proc.stdout:
        raise SystemExit(
            "vaspen-mcp.exe smoke failed — "
            f"rc={proc.returncode}, stdout={proc.stdout!r}, "
            f"stderr={proc.stderr[-400:]!r}")
    print(f"MCP smoke test OK — {proc.stdout.strip()}")


if __name__ == "__main__":
    if "--nuitka" in sys.argv:
        build_nuitka()
    else:
        build_pyinstaller(smoke="--smoke" in sys.argv,
                          with_mcp="--with-mcp" in sys.argv)
