"""Keep the help menu, offline guides and distributed examples in agreement."""

from html.parser import HTMLParser
from pathlib import Path
import re
import shutil
import sys

import pytest

from scripts.build import BUNDLED_DOCS
from scripts.manual import render_guides
from vaspen import __version__
from vaspen.ui.main_window import MainWindow

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("lang", ["en", "zh"])
def test_guide_sections_and_illustrations(lang):
    path = ROOT / "docs" / f"user-guide-{lang}.md"
    text = path.read_text("utf-8")
    assert __version__ in text
    assert re.findall(r"^## (\d+)\.", text, re.M) == [str(i) for i in range(1, 21)]
    illustrations = re.findall(r"!\[[^\]]+\]\(([^)]+)\)", text)
    assert len(illustrations) == 10
    assert {f"media/{name}-{lang}.png" for name in
            ("examples", "mp", "cut", "rebox", "box")} <= set(illustrations)
    for image in illustrations:
        assert "docs/" + image in BUNDLED_DOCS
        source = path.parent / image
        assert source.is_file() and not source.is_symlink()
        assert source.read_bytes().startswith(b"\x89PNG")
    assert "001-scf-c-diamond" in text
    assert "C_diamond.vasp" in text


class _Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.ids = set()
        self.images = 0

    def handle_starttag(self, tag, attrs):
        attr = dict(attrs)
        if "id" in attr:
            assert attr["id"] not in self.ids
            self.ids.add(attr["id"])
        if tag == "a":
            self.links.append(attr["href"])
        if tag == "img":
            assert attr["src"].startswith("data:image/png;base64,")
            self.images += 1
        assert tag not in ("script", "iframe")


def test_offline_guide_navigation(tmp_path):
    pytest.importorskip("markdown", reason="HTML rendering requires deploy extras")
    for file in BUNDLED_DOCS:
        if file.startswith("docs/"):
            target = tmp_path / file
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / file, target)
    guides = tmp_path / "docs"
    render_guides(guides, __version__)
    for lang, other in (("zh", "en"), ("en", "zh")):
        parser = _Links()
        parser.feed((guides / f"user-guide-{lang}.html").read_text("utf-8"))
        assert parser.images == 10
        fragments = [link[1:] for link in parser.links if link.startswith("#")]
        assert len(fragments) >= 20
        assert set(fragments) <= parser.ids
        assert f"user-guide-{other}.html" in parser.links


@pytest.mark.parametrize("lang", ["zh", "en"])
def test_help_selects_localized_packaged_manual(lang, tmp_path, qtbot, monkeypatch):
    import vaspen.ui.main_window as ui

    opened = []

    class Services:
        @staticmethod
        def openUrl(url):
            opened.append(Path(url.toLocalFile()))
            return True

    win = MainWindow()
    qtbot.addWidget(win)
    win._config.language = lang
    path = tmp_path / "docs" / f"user-guide-{lang}.html"
    path.parent.mkdir()
    path.write_text("guide", encoding="utf-8")
    monkeypatch.setattr(ui, "QDesktopServices", Services)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "VASPen.exe"))
    win.act_guide.trigger()
    assert opened == [path]
