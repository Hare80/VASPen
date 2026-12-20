"""Tests for the release-build file selection (publish isolation,
§7.16): the zip may only contain COMMITTED repository files."""

from __future__ import annotations

import os
import json
import shutil
import stat
import subprocess
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import build
from scripts.build import _tracked_examples

HAS_GIT = shutil.which("git") is not None


def test_smoke_only_stops_the_process_it_started(tmp_path, monkeypatch):
    log = tmp_path / "test.log"
    log.write_bytes(b"VASPen started (old session)\n")
    commands = []

    class Process:
        pid = 123

        def poll(self):
            return None

        def wait(self, **kwargs):
            return 0

    def launch(*args, **kwargs):
        with log.open("ab") as handle:
            handle.write(b"VASPen started (test)\n")
        return Process()

    def command(args, **kwargs):
        commands.append(args)
        return subprocess.CompletedProcess(args, 0, stdout="")

    monkeypatch.setattr(build, "_frozen_log_path", lambda: log)
    monkeypatch.setattr(subprocess, "Popen", launch)
    monkeypatch.setattr(subprocess, "run", command)
    build._smoke_test()
    assert commands[-1] == ["taskkill", "/T", "/F", "/PID", "123"]


def _init_repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    ex = root / "examples"
    ex.mkdir(parents=True)
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.email", "t@t"], cwd=root,
                   check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=root,
                   check=True)
    return root


def _with_catalog(root: Path) -> Path:
    item = dict(path="01-basics/Cu.vasp", formula="Cu", sites=1,
                name_en="Copper", name_zh="铜", guide_en="View the cell", guide_zh="查看晶胞")
    directory = root / "examples"
    (directory / "catalog.json").write_text(
        json.dumps({"schema": 1, "items": [item]}), encoding="utf-8")
    path = directory / item["path"]
    path.parent.mkdir()
    return path


@pytest.mark.skipif(not HAS_GIT, reason="git not available")
def test_only_committed_examples_bundle(tmp_path):
    root = _init_repo(tmp_path)
    public = _with_catalog(root)
    public.write_text("committed", encoding="utf-8")
    (public.parent / "unlisted.vasp").write_text("unlisted", encoding="utf-8")
    subprocess.run(["git", "add", "examples"], cwd=root, check=True)
    subprocess.run(["git", "commit", "-qm", "demo"], cwd=root,
                   check=True)
    # personal file on disk, and a merely STAGED one — neither ships
    (root / "examples" / "personal.vasp").write_text("mine",
                                                     encoding="utf-8")
    (root / "examples" / "staged.vasp").write_text("staged",
                                                   encoding="utf-8")
    subprocess.run(["git", "add", "examples/staged.vasp"], cwd=root,
                   check=True)
    files = [f.name for f in _tracked_examples(root)]
    assert sorted(files) == ["Cu.vasp", "catalog.json"]


@pytest.mark.skipif(not HAS_GIT, reason="git not available")
def test_fresh_repo_never_bundles_index(tmp_path):
    root = _init_repo(tmp_path)
    (root / "examples" / "draft.txt").write_bytes(b"draft")
    subprocess.run(["git", "add", "examples"], cwd=root, check=True)
    assert _tracked_examples(root) == []


def _isolated_dist(root, monkeypatch):
    dest = root / "dist" / "VASPen"
    monkeypatch.setattr(build, "ROOT", root)
    monkeypatch.setattr(build, "RESOURCES", root / "vaspen" / "resources")
    monkeypatch.setattr(build, "DIST_APP", dest)
    monkeypatch.setattr(build, "BUILD_DIR", root / "build")
    monkeypatch.setattr(build, "BUNDLED_DOCS", [])
    return dest


def test_without_git_examples_stay_empty(tmp_path, monkeypatch):
    root = tmp_path / "plain"
    (root / "examples").mkdir(parents=True)
    (root / "examples" / "draft.txt").write_bytes(b"unverified")
    dest = _isolated_dist(root, monkeypatch)
    (dest / "examples").mkdir(parents=True)
    (dest / "examples" / "stale.txt").write_bytes(b"stale")

    def _no_git(*a, **k):
        raise OSError("git not found")

    monkeypatch.setattr(build.subprocess, "run", _no_git)
    assert _tracked_examples(root) == []
    build._bundle_release_files()
    assert list((dest / "examples").iterdir()) == []
    with pytest.raises(SystemExit, match="HEAD"):
        build._resource_files()


def test_bundle_rejects_linked_output_before_cleaning(tmp_path, monkeypatch):
    dest = _isolated_dist(tmp_path, monkeypatch)
    (dest / "examples").mkdir(parents=True)
    marker = dest / "examples" / "marker"
    marker.touch()
    lstat = Path.lstat

    def linked_parent(path):
        if path == dest:
            # Simulate a Windows junction without creating a real one.
            return SimpleNamespace(st_mode=stat.S_IFDIR,
                                   st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT)
        return lstat(path)

    monkeypatch.setattr(Path, "lstat", linked_parent)
    with pytest.raises(SystemExit, match="links"):
        build._bundle_release_files()
    assert marker.exists()


@pytest.mark.skipif(not HAS_GIT, reason="git not available")
def test_bundle_uses_actual_blobs_and_removes_stale_examples(tmp_path, monkeypatch):
    root = _init_repo(tmp_path)
    dest = _isolated_dist(root, monkeypatch)
    stale = dest / "examples" / "old"
    stale.mkdir(parents=True)
    (stale / "draft.txt").write_bytes(b"stale")
    public = _with_catalog(root)
    public.write_bytes(b"published\x00\n")
    (public.parent / "POTCAR").write_bytes(b"exclude")
    subprocess.run(["git", "add", "examples"], cwd=root, check=True)
    # A mode-120000 entry also works on Windows without symlink privileges.
    oid = subprocess.check_output(
        ["git", "rev-parse", ":examples/01-basics/Cu.vasp"], cwd=root,
        text=True).strip()
    subprocess.run(["git", "update-index", "--add", "--cacheinfo",
                    f"120000,{oid},examples/link"], cwd=root, check=True)
    subprocess.run(["git", "commit", "-qm", "sample"], cwd=root, check=True)
    public.write_bytes(b"staged")
    subprocess.run(["git", "add", "examples"], cwd=root, check=True)
    public.write_bytes(b"modified")
    (root / "examples" / "link").write_bytes(b"worktree")
    assert set(_tracked_examples(root)) == {public, root / "examples" / "catalog.json"}
    build._bundle_release_files()
    archive = build._make_zip("0.0")
    with zipfile.ZipFile(archive) as zf:
        files = [name for name in zf.namelist() if not name.endswith("/")]
        assert set(files) == {"VASPen/examples/01-basics/Cu.vasp",
                              "VASPen/examples/catalog.json"}
        assert zf.read("VASPen/examples/01-basics/Cu.vasp") == b"published\x00\n"

    # A failed blob read must never fall back to the modified file.
    monkeypatch.setattr(build, "_read_blob", lambda *_: None)
    build._bundle_release_files()
    assert list((dest / "examples").iterdir()) == []


@pytest.mark.skipif(not HAS_GIT, reason="git not available")
def test_packagers_only_receive_verified_runtime_assets(tmp_path, monkeypatch):
    root = _init_repo(tmp_path)
    _isolated_dist(root, monkeypatch)
    assets = build.RESOURCES
    for name in (*build.PUBLIC_RESOURCES, "icons/source.png",
                 "potcars/demo/POTCAR", "themes/extra.qss"):
        src = assets / name
        src.parent.mkdir(parents=True, exist_ok=True)
        src.write_bytes(b"public")
    subprocess.run(["git", "add", "vaspen"], cwd=root, check=True)
    subprocess.run(["git", "commit", "-qm", "assets"], cwd=root, check=True)
    (assets / "i18n" / "draft.qm").write_bytes(b"draft")
    (assets / "i18n" / "vaspen_zh.qm").write_bytes(b"current")
    (assets / "themes" / "dark.qss").write_bytes(b"current")
    captured = {}
    run = subprocess.run

    def capture(cmd, **kwargs):
        if cmd[0] == "git":
            return run(cmd, **kwargs)
        captured[cmd[2]] = cmd

    monkeypatch.setattr(build.subprocess, "run", capture)
    monkeypatch.setattr(build, "_read_version", lambda: "0.0")
    monkeypatch.setattr(build, "_write_version_file", lambda _: root / "version")
    monkeypatch.setattr(build, "_bundle_release_files", lambda: None)
    monkeypatch.setattr(build, "_make_zip", lambda *a, **kw: None)
    monkeypatch.setattr(build, "_verify_dist", lambda *a, **kw: None)
    build.build_pyinstaller()
    build.build_nuitka()
    expected = {assets / name for name in build.PUBLIC_RESOURCES}
    pyinstaller = captured["PyInstaller"]
    assert {Path(pyinstaller[i + 1].rsplit(os.pathsep, 1)[0])
            for i, flag in enumerate(pyinstaller) if flag == "--add-data"} == expected
    nuitka = captured["nuitka"]
    assert not any(flag.startswith("--include-data-dir") for flag in nuitka)
    assert {Path(flag.split("=", 2)[1]) for flag in nuitka
            if flag.startswith("--include-data-files=")} == expected

    (assets / "icons" / "app.png").write_bytes(b"modified")
    with pytest.raises(SystemExit, match="Icon"):
        build._resource_files()
