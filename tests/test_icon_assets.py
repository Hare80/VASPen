"""Regression tests for icon occupancy, scaling, native frames and fallbacks."""

from __future__ import annotations

import importlib.util
import struct
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import QSize

from scripts import build
from vaspen.icon_sizes import APP_ICON_SIZES

REPO = Path(__file__).parent.parent
ICON_DIR = REPO / "vaspen" / "resources" / "icons"
SOURCE = ICON_DIR / "vaspen_icon.png"


def _load_make_icon():
    """scripts/ is not a package — load make_icon.py by path so its
    pure functions are importable in tests."""
    spec = importlib.util.spec_from_file_location(
        "make_icon", REPO / "scripts" / "make_icon.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


make_icon = _load_make_icon()


def _ico_entries(path: Path) -> list[tuple[int, int]]:
    """(width, height) of every entry in an ICO file (width 0 in the
    header means 256, per the ICO spec)."""
    data = path.read_bytes()
    assert data[:4] == b"\x00\x00\x01\x00"
    count = struct.unpack_from("<H", data, 4)[0]
    sizes = []
    for i in range(count):
        w, h = data[6 + 16 * i], data[7 + 16 * i]
        sizes.append((256 if w == 0 else w, 256 if h == 0 else h))
    return sizes


def _ico_payload_magics(path: Path) -> list[bytes]:
    """First 4 bytes of every entry's payload (the encoding check)."""
    data = path.read_bytes()
    count = struct.unpack_from("<H", data, 4)[0]
    magics = []
    for i in range(count):
        entry = 6 + 16 * i
        payload_off = struct.unpack_from("<I", data, entry + 12)[0]
        magics.append(data[payload_off:payload_off + 4])
    return magics


def test_source_art_committed():
    """The source artwork lives in the repo (regeneration must never
    depend on a file outside it) and is structurally intact."""
    assert SOURCE.exists(), "source art missing — restore vaspen_icon.png"
    with Image.open(SOURCE) as im:
        assert im.size == (1536, 1024)
        assert im.mode == "RGBA"
        # Alpha bbox strictly inside the canvas: the art floats in a
        # transparent margin.
        bbox = im.getchannel("A").getbbox()
        assert bbox[0] > 0 and bbox[1] > 0
        assert bbox[2] < 1536 and bbox[3] < 1024


def test_fit_preserves_every_visible_source_pixel():
    with Image.open(SOURCE) as src:
        alpha = src.getchannel("A")
        visible = alpha.point(lambda a: 255 if a >= 8 else 0).getbbox()
        tile = src.crop(visible)
        square = make_icon.icon_canvas(src)
        assert square.width == square.height == max(tile.size)
        x = (square.width - tile.width) // 2
        y = (square.height - tile.height) // 2
        restored = square.crop((x, y, x + tile.width, y + tile.height))
        assert restored.convert("RGB").tobytes() == tile.convert("RGB").tobytes()
        assert restored.getchannel("A").getextrema() == (0, 255)


def test_transparent_noise_does_not_shrink_or_stretch_a_mark():
    image = Image.new("RGBA", (500, 250), (255, 255, 255, 1))
    image.paste((50, 90, 170, 254), (170, 30, 270, 190))
    square = make_icon.icon_canvas(image)
    assert square.size == (160, 160)
    assert square.getchannel("A").getbbox() == (30, 0, 130, 160)
    assert square.getpixel((30, 0)) == (50, 90, 170, 255)
    with pytest.raises(ValueError, match="transparent"):
        make_icon.icon_canvas(Image.new("RGBA", (64, 64)))


def test_native_sizes_cover_windows_scaling():
    # File list / title bar, taskbar and large shell icons, respectively.
    needed = {base * pct // 100 for base in (16, 24, 32)
              for pct in (100, 125, 150, 175, 200, 225, 250, 275, 300, 350, 400)}
    assert needed | {256} <= set(APP_ICON_SIZES)
    assert tuple(sorted(set(APP_ICON_SIZES))) == APP_ICON_SIZES
    assert all(f"icons/app_{size}.png" in build.PUBLIC_RESOURCES for size in APP_ICON_SIZES)
    assert not any("vaspen_icon" in p for p in build.PUBLIC_RESOURCES)


@pytest.mark.parametrize("size", APP_ICON_SIZES)
def test_icon_fills_slot_and_remains_legible(size):
    with Image.open(ICON_DIR / f"app_{size}.png") as frame:
        alpha = frame.getchannel("A")
        x0, y0, x1, y1 = alpha.point(lambda a: 255 if a >= 128 else 0).getbbox()
        assert x1 - x0 >= size * .95
        assert y1 - y0 >= size * .90
        assert abs(x0 + x1 - size) <= 1 and abs(y0 + y1 - size) <= 1
        assert 0.84 < sum(alpha.tobytes()) / (255 * size * size) < .97
        assert frame.getpixel((0, 0))[3] < 32
        # Keep the white pen nib and the gold tip visible even at 16 px.
        nib = frame.crop((int(.39*size), int(.23*size), int(.8*size), int(.65*size)))
        tip = frame.crop((int(.22*size), int(.56*size), int(.5*size), int(.86*size)))
        assert np.any(np.asarray(nib).min(axis=2) > 190)
        r, _, b, a = np.asarray(tip, dtype=int).T
        assert np.any((r > 180) & (r - b > 55) & (a > 190))


def test_render_icon_set_outputs(tmp_path):
    """The full set is written, all square, all exact sizes, with the
    alpha normalized to full opacity."""
    written = make_icon.render_icon_set(SOURCE, tmp_path)
    assert set(written) == set(APP_ICON_SIZES)
    for size, path in written.items():
        with Image.open(path) as im:
            assert im.size == (size, size)
            assert im.mode == "RGBA"
    with Image.open(tmp_path / "app.png") as im:
        # Keep a square high-resolution fallback for reduced installations.
        assert im.size == (256, 256)
    with Image.open(tmp_path / "app_256.png") as im:
        # The source PNG tops out at alpha 254; the render must be
        # fully opaque where the art is meant to be.
        assert im.getchannel("A").getextrema()[1] == 255
    assert (tmp_path / "app.ico").exists()


def test_committed_assets_match_fresh_render(tmp_path):
    """Every committed asset is pixel-identical to a fresh render
    from the source — no drift, no hand edits, no lost content."""
    make_icon.render_icon_set(SOURCE, tmp_path)
    names = ["app.png", *[f"app_{s}.png" for s in make_icon.PNG_SIZES]]
    for name in names:
        with Image.open(tmp_path / name) as fresh, \
                Image.open(ICON_DIR / name) as committed:
            assert fresh.tobytes() == committed.tobytes(), name


def test_ico_entries():
    """The EXE input uses the exact PNGs the window can load separately."""
    path = ICON_DIR / "app.ico"
    assert _ico_entries(path) == [(s, s) for s in APP_ICON_SIZES]
    assert all(magic == b"\x89PNG" for magic in _ico_payload_magics(path))
    data = path.read_bytes()
    for index, size in enumerate(APP_ICON_SIZES):
        length, offset = struct.unpack_from("<II", data, 6 + 16 * index + 8)
        assert data[offset:offset + length] == (ICON_DIR / f"app_{size}.png").read_bytes()


def test_executable_and_window_sources_have_identical_frames(qapp):
    from PySide6.QtGui import QImage
    from vaspen.main import _load_app_icon

    icon = _load_app_icon(ICON_DIR)
    for size in APP_ICON_SIZES:
        frame = icon.pixmap(QSize(size, size), 1.0).toImage()
        source = QImage(str(ICON_DIR / f"app_{size}.png"))
        assert frame.width() == frame.height() == size
        # Qt's pixmap conversion stores premultiplied colors.
        assert frame.convertToFormat(QImage.Format_ARGB32_Premultiplied) == (
            source.convertToFormat(QImage.Format_ARGB32_Premultiplied))


def test_invalid_ico_falls_back_to_size_specific_png(qapp, tmp_path):
    from vaspen.main import _load_app_icon

    (tmp_path / "app.ico").write_bytes(b"not a valid icon")
    for size in (20, 30, 40):
        name = f"app_{size}.png"
        (tmp_path / name).write_bytes((ICON_DIR / name).read_bytes())
    icon = _load_app_icon(tmp_path)
    assert sorted(s.width() for s in icon.availableSizes()) == [20, 30, 40]


@pytest.mark.parametrize("percent", [100, 125, 150, 175, 200, 250, 300, 400])
def test_logical_sizes_resolve_at_display_scale(qapp, percent):
    from vaspen.main import _load_app_icon

    icon = _load_app_icon(ICON_DIR)
    for base in (16, 24, 32):
        pixels = base * percent // 100
        frame = icon.pixmap(QSize(base, base), percent / 100)
        assert frame.size() == QSize(pixels, pixels)
        assert frame.deviceIndependentSize().width() == pytest.approx(base)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows native icon reader")
def test_shell_decodes_title_taskbar_and_explorer_frames(qapp):
    import ctypes
    from ctypes import wintypes as wt
    from PySide6.QtGui import QImage

    user = ctypes.WinDLL("user32")
    extract = user.PrivateExtractIconsW
    extract.argtypes = [wt.LPCWSTR, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                        ctypes.POINTER(wt.HICON), ctypes.POINTER(wt.UINT), wt.UINT, wt.UINT]
    extract.restype = wt.UINT
    user.DestroyIcon.argtypes = [wt.HICON]
    for size in APP_ICON_SIZES:
        handle = wt.HICON()
        assert extract(str(ICON_DIR / "app.ico"), 0, size, size,
                       ctypes.byref(handle), None, 1, 0) == 1
        try:
            frame = QImage.fromHICON(handle.value).convertToFormat(QImage.Format_RGBA8888)
            assert frame.size() == QSize(size, size)
            alpha = np.frombuffer(frame.constBits(), dtype=np.uint8)[3::4]
            assert alpha.mean() > 0.84 * 255
        finally:
            user.DestroyIcon(handle)


def test_load_app_icon_not_null(qapp):
    """The runtime loader finds the committed assets and carries all
    registered sizes."""
    from vaspen.main import _load_app_icon

    icon = _load_app_icon(ICON_DIR)
    assert not icon.isNull()
    sizes = {(s.width(), s.height()) for s in icon.availableSizes()}
    for size in APP_ICON_SIZES:
        assert (size, size) in sizes, sizes


def test_aumid_constant():
    """The taskbar AppUserModelID is versionless — grouping stays
    stable across upgrades."""
    from vaspen.main import WINDOWS_APP_USER_MODEL_ID

    assert WINDOWS_APP_USER_MODEL_ID == "VASPen"


def test_icons_dir_dev_mode(monkeypatch):
    """Dev mode resolves icons next to the package, not via _MEIPASS."""
    from vaspen.main import _icons_dir

    monkeypatch.delattr(sys, "_MEIPASS", raising=False)
    assert _icons_dir() == ICON_DIR


def test_icons_dir_frozen(tmp_path):
    """Frozen (PyInstaller onedir) resolves via _MEIPASS + the package
    layout — the entry script is flattened to _internal/main.py while
    the data keeps vaspen/resources, so __file__-relative paths are
    wrong there. (The exe shipped with a NULL window icon until this
    was fixed.)"""
    from vaspen.main import _icons_dir

    setattr(sys, "_MEIPASS", str(tmp_path))  # monkeypatch needs it to exist
    try:
        assert _icons_dir() == tmp_path / "vaspen" / "resources" / "icons"
    finally:
        del sys._MEIPASS


def test_main_window_icon_smoke(qapp, qtbot):
    """Replicates main()'s icon order: app icon set before the window
    exists, window icon set explicitly — both non-null."""
    from vaspen.main import _load_app_icon
    from vaspen.ui.main_window import MainWindow

    icon = _load_app_icon(ICON_DIR)
    qapp.setWindowIcon(icon)
    window = MainWindow()
    qtbot.addWidget(window)
    window.setWindowIcon(qapp.windowIcon())
    assert not qapp.windowIcon().isNull()
    assert not window.windowIcon().isNull()


@pytest.mark.skipif(sys.platform != "win32",
                    reason="Windows-only shell32 API")
def test_set_windows_app_id_win32():
    from vaspen.main import _set_windows_app_id

    _set_windows_app_id()  # must not raise
