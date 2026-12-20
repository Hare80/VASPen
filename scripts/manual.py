"""Compile the two Markdown guides into offline HTML at release time."""

from __future__ import annotations

import base64
import html
import re
from pathlib import Path

_STYLES = """
:root {color-scheme:light dark;--paper:#fff;--page:#f1f5fa;--text:#172b46;--muted:#536a86;
       --line:#d6e1ee;--accent:#125fbb;--box:#eaf3ff}
* {box-sizing:border-box}
html {scroll-padding-top:1.5rem}
body {font:16px/1.75 system-ui,"Microsoft YaHei UI",sans-serif;color:var(--text);
      margin:0;background:var(--page);overflow-wrap:anywhere}
main {max-width:1280px;margin:auto;display:grid;grid-template-columns:17rem minmax(0,1fr)}
aside {position:sticky;top:0;align-self:start;overflow:auto;max-height:100vh;
       padding:2rem 1.2rem;font-size:.9rem}
article {background:var(--paper);padding:clamp(1rem,4vw,4rem);min-width:0}
header {font-size:1.4rem;font-weight:750;margin:0 0 .5rem}
header small {font-size:.8rem;color:var(--muted);font-weight:500}
nav ul {padding:0;list-style:none}
nav li>a {display:block;padding:.25rem .4rem;color:var(--text);border-radius:4px}
nav ul ul {padding-left:1.3rem;font-size:.85rem}
nav ul ul a {color:var(--muted)}
nav li>a:hover {background:var(--box);text-decoration:none;color:var(--accent)}
a {color:var(--accent);text-underline-offset:3px}
h1,h2,h3 {line-height:1.35;text-wrap:balance}
h1 {font-size:2rem;margin-top:0}
h2 {border-top:1px solid var(--line);padding-top:1.5rem;margin-top:2.3rem;font-size:1.45rem}
h3 {font-size:1.15rem;margin-top:1.7rem}
p {margin:.8rem 0}
li {margin-bottom:.35rem}
nav li {margin:0}
table {border-collapse:collapse;width:100%;font-size:.92rem}
th,td {border:1px solid var(--line);text-align:left;vertical-align:top;padding:.48rem .7rem}
th {background:var(--page)}
code {font: .9em/1.55 Consolas,monospace;background:var(--page);padding:.1em .25em;border-radius:4px}
pre {background:#11253f;color:#e8f5ff;padding:1rem;overflow:auto;border-radius:.5rem}
pre code {background:transparent;padding:0}
blockquote {margin:1rem 0;padding:.25rem 1rem;border-left:4px solid var(--accent);background:var(--box)}
img {height:auto;max-width:100%;display:block;margin:1.35rem auto;border:1px solid var(--line);border-radius:.5rem}
@media(prefers-color-scheme:dark){
:root {--paper:#1c2432;--page:#121a26;--line:#394965;--accent:#84beff;
       --text:#ecf3ff;--muted:#abbfd7;--box:#253956}
}
@media(max-width:830px){
main {display:block} aside {position:static;max-height:none;padding:1rem 1.3rem}
nav {max-height:14rem;overflow:auto} nav ul ul {display:none}
table {display:block;overflow:auto}
}
@media print{
:root {--paper:white;--page:white;--text:#111;--muted:#333;--accent:#143869;--line:#bbb;--box:white}
main,article {display:block;padding:0} aside {display:none}
body {font-size:10.5pt} h2,h3 {break-after:avoid}
tr,img,pre {break-inside:avoid} pre {white-space:pre-wrap;color:#111;background:#fafafa}
img {max-height:14cm}
}
"""


def _embed_image(match: re.Match, root: Path) -> str:
    source = root / match.group(1)
    if source.is_symlink() or not source.resolve().is_relative_to(root.resolve()):
        raise ValueError("Only packaged guide illustrations may be embedded.")
    data = base64.b64encode(source.read_bytes()).decode("ascii")
    return f'src="data:image/png;base64,{data}"'


def render_guides(directory: Path, version: str) -> None:
    """Render directly from the packaged sources, with no network requests."""
    try:
        from markdown import Markdown
        from markdown.extensions.toc import TocExtension, slugify_unicode
    except ImportError as exc:
        raise SystemExit('Install the deploy dependencies with pip install ".[deploy]"') from exc

    for lang, other, switch, contents in (
        ("zh", "en", "English", "目录"),
        ("en", "zh", "中文", "Contents"),
    ):
        source = directory / f"user-guide-{lang}.md"
        engine = Markdown(extensions=[
            "tables", "fenced_code", "sane_lists",
            TocExtension(toc_depth="2-3", slugify=slugify_unicode),
        ])
        body = engine.convert(source.read_text("utf-8"))
        body = body.replace(f'href="user-guide-{other}.md"',
                            f'href="user-guide-{other}.html"')
        body = re.sub(r'src="(media/[\w-]+\.png)"',
                      lambda m: _embed_image(m, directory), body)
        title = "VASPen 用户指南" if lang == "zh" else "VASPen User Guide"
        document = f"""<!doctype html>
<html lang="{lang}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'">
<title>{title} · {html.escape(version)}</title>
<style>{_STYLES}</style>
</head>
<body>
<main>
<aside>
<header>VASPen <small>v{html.escape(version)}</small></header>
<a href="user-guide-{other}.html" lang="{other}">{switch}</a>
<nav aria-label="{contents}">{engine.toc}</nav>
</aside>
<article>{body}</article>
</main>
</body>
</html>
"""
        destination = source.with_suffix(".html")
        if destination.is_symlink():
            raise ValueError("Refusing to replace a linked manual.")
        destination.write_text(document, encoding="utf-8", newline="\n")
