"""Build the application icons from the unmodified VASPen source artwork.

Run python scripts/make_icon.py [source.png] from a checkout. Each size is
sampled from the high-resolution mark, including the images inside the ICO.
"""

from pathlib import Path
import sys

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(ROOT))

from vaspen.icon_sizes import APP_ICON_SIZES

ICON_DIR = ROOT / "vaspen" / "resources" / "icons"
SOURCE_NAME = "vaspen_icon.png"
PNG_SIZES = ICO_SIZES = APP_ICON_SIZES
SMALL_MAX = 40


def icon_canvas(image: Image.Image) -> Image.Image:
    """Fit the visible mark into a square, keeping proportions and soft corners.

    The master is landscape and has near-invisible alpha noise far beyond
    the blue tile. A nonzero-alpha bounding box alone retains those margins.
    A threshold determines the bounds only, never the alpha of the artwork.
    """
    source = image.convert("RGBA")
    alpha = source.getchannel("A")
    maximum = alpha.getextrema()[1]
    if not maximum:
        raise ValueError("The icon source is entirely transparent.")
    if maximum != 255:
        alpha = alpha.point(lambda value: min(255, round(value * 255 / maximum)))
        source.putalpha(alpha)
    bounds = alpha.point(lambda value: 255 if value >= 8 else 0).getbbox()
    tile = source.crop(bounds)
    side = max(tile.size)
    if tile.width == tile.height:
        return tile
    canvas = Image.new("RGBA", (side, side))
    canvas.paste(tile, ((side - tile.width) // 2, (side - tile.height) // 2))
    return canvas


def _small_master(source: Path, default: Image.Image) -> Image.Image:
    """Render the optional small-size artwork offline, without a GUI."""
    path = source.with_name(source.stem + "_small.svg")
    if not path.exists():
        return default
    from PySide6.QtGui import QImage, QPainter
    from PySide6.QtSvg import QSvgRenderer

    renderer = QSvgRenderer(str(path))
    if not renderer.isValid():
        raise ValueError("Invalid small application icon SVG.")
    side = 512
    image = QImage(side, side, QImage.Format_RGBA8888)
    image.fill(0)
    with QPainter(image) as painter:
        painter.setRenderHint(QPainter.Antialiasing)
        renderer.render(painter)
    return Image.frombytes("RGBA", (side, side), bytes(image.constBits()))


def render_icon_set(source: Path, out_dir: Path) -> dict[int, Path]:
    """Produce identical artwork for the window icon and every EXE size."""
    with Image.open(source) as artwork:
        master = icon_canvas(artwork)
    small = _small_master(source, master)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = {}
    written = {}
    for size in APP_ICON_SIZES:
        source_frame = small if size <= SMALL_MAX else master
        frame = source_frame.resize((size, size), Image.Resampling.LANCZOS)
        frames[size] = frame
        path = out_dir / f"app_{size}.png"
        frame.save(path)
        written[size] = path
    (out_dir / "app.png").write_bytes(written[256].read_bytes())
    # Supplying all exact frames prevents Pillow resampling the 256 px
    # thumbnail a second time for the title bar and taskbar.
    frames[256].save(out_dir / "app.ico", format="ICO",
                     sizes=[frame.size for frame in frames.values()],
                     append_images=[im for size, im in frames.items() if size != 256])
    return written


def main(argv: list[str] | None = None) -> int:
    args = sys.argv if argv is None else argv
    source = Path(args[1]) if len(args) > 1 else ICON_DIR / SOURCE_NAME
    if not source.is_file():
        print("Icon source not found.", file=sys.stderr)
        return 1
    written = render_icon_set(source, ICON_DIR)
    print("Generated application icon sizes (px):", ", ".join(map(str, written)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
