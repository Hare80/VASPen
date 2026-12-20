"""Local-only dialog tests. No MP account, outside files or network is used."""

from __future__ import annotations

import json
from pathlib import Path
from threading import Event

import numpy as np
import pytest
from PySide6.QtCore import QTimer, Qt
from PySide6.QtWidgets import QApplication, QFileDialog, QLineEdit, QMessageBox

from vaspen.core.examples import parse_catalog
from vaspen.core.file_io import FileIO
from vaspen.core.materials_project import MPError, Material, SearchPage, Thermodynamics
from vaspen.ui import materials_project_dialog as remote
from vaspen.ui.examples_dialog import ExamplesDialog
from vaspen.ui.main_window import MainWindow
from vaspen.utils.config import AppConfig


@pytest.fixture
def window(qtbot):
    w = MainWindow()
    qtbot.addWidget(w)
    return w


@pytest.fixture
def samples(tmp_path, si_bulk):
    root = tmp_path / "catalog"
    records = []
    for path, label in (("01-basics/Si.vasp", "Silicon"),
                        ("06-neb/test/initial/POSCAR", "Two endpoints")):
        first = root / path
        first.parent.mkdir(parents=True)
        si_bulk.write(first, format="vasp")
        record = dict(path=path, name_en=label, name_zh="示例", guide_en="Inspect",
                      guide_zh="查看", formula="Si", sites=2)
        if path.startswith("06"):
            record["final"] = path.replace("/initial/", "/final/")
            last = root / record["final"]
            last.parent.mkdir()
            moved = si_bulk.copy()
            moved.positions[1, 0] += .1
            moved.write(last, format="vasp")
        records.append(record)
    (root / "catalog.json").write_text(json.dumps({"schema": 1, "items": records}))
    (root / "ignored.vasp").write_text("Do not list me")
    return root


def _page(atoms, offset=0, *, more=False):
    rows = tuple(Material(f"mp-{100 + offset + i}", "Si", atoms.copy(),
                          (Thermodynamics("GGA/GGA+U/r²SCAN", -1., val),))
                 for i, val in enumerate((.1, None, .0)))
    return SearchPage(rows, offset, 28 if more else 3, more, 0, False)


def test_offline_examples_are_separate_from_mp_and_filterable(qtbot, samples, monkeypatch):
    monkeypatch.setattr(remote, "search", lambda *_: pytest.fail("unexpected network"))
    dlg = ExamplesDialog(root=samples)
    qtbot.addWidget(dlg)
    qtbot.waitUntil(lambda: dlg._open.isEnabled(), timeout=6000)
    assert len(dlg._examples) == 2
    assert dlg.path.name == "Si.vasp"
    assert dlg._preview._repeat.isChecked()
    assert len(dlg._preview._viewport._atom_pos) == 16
    assert len(dlg.inspection.atoms) == 2
    dlg._search.setText("endpoints")
    qtbot.waitUntil(lambda: dlg._neb.isEnabled())
    initial = dlg.inspection.atoms.positions.copy()
    dlg._final.click()
    qtbot.waitUntil(lambda: dlg._open.isEnabled())
    assert not np.allclose(initial, dlg.inspection.atoms.positions)
    dlg._prepare_neb()
    assert dlg.final_path.parent.name == "final"
    assert dlg.path.parent.name == "initial"


@pytest.mark.parametrize("bad", ["../data.vasp", "/tmp/input.vasp",
                                 "01-basics/../input.cif", "01-basics/mp-149.cif",
                                 "01-basics/secret.json", "06-neb/x/final/POSCAR"])
def test_catalog_rejects_unreviewed_paths(samples, bad):
    data = json.loads((samples / "catalog.json").read_text())
    data["items"][0]["path"] = bad
    with pytest.raises(ValueError):
        parse_catalog(json.dumps(data))


def test_browser_does_not_read_unlisted_files(qtbot, samples):
    (samples / "catalog.json").write_text("not JSON")
    dlg = ExamplesDialog(root=samples)
    qtbot.addWidget(dlg)
    assert not dlg._open.isEnabled()
    assert dlg._list.topLevelItemCount() == 0


def test_explicit_search_paging_sort_and_original_cell(qtbot, si_bulk, monkeypatch):
    calls = []

    def service(query, offset, secret, cancel):
        calls.append((query, offset, bool(secret)))
        return _page(si_bulk, offset, more=not offset)

    monkeypatch.setenv("MP_API_KEY", "E" * 32)
    monkeypatch.setattr(remote, "search", service)
    dlg = remote.MaterialsProjectDialog()
    qtbot.addWidget(dlg)
    assert not calls
    dlg._example("Si")
    qtbot.waitUntil(lambda: dlg._open.isEnabled(), timeout=5000)
    assert dlg._selection.material_id == "mp-100"
    assert len(dlg._preview._viewport._atom_pos) == 16
    dlg._sort.setChecked(True)
    qtbot.waitUntil(lambda: dlg._open.isEnabled())
    assert dlg._selection.material_id == "mp-102"
    assert dlg._energies.item(0, 2).text() == "0.0000"
    dlg._results.setCurrentCell(2, 1)
    qtbot.waitUntil(lambda: dlg._open.isEnabled())
    assert dlg._energies.item(0, 2).text() == "—"
    dlg._next.click()
    qtbot.waitUntil(lambda: dlg._open.isEnabled())
    assert dlg._selection.material_id == "mp-127"
    dlg._back.click()
    qtbot.waitUntil(lambda: dlg._open.isEnabled())
    assert calls == [("Si", 0, False), ("Si", 25, False)]  # previous page cached
    dlg._open.click()
    assert dlg.material.material_id == "mp-102"
    assert len(dlg.material.atoms) == 2
    assert not dlg._key and not dlg._pages


def test_cancelled_search_cannot_replace_newer_results(qtbot, si_bulk, monkeypatch):
    started = Event()
    stopped = Event()

    def service(query, offset, key, cancel):
        if query == "Si":
            started.set()
            cancel.wait(4)
            stopped.set()
            return _page(si_bulk, 20)
        return _page(si_bulk, 0)

    monkeypatch.setattr(remote, "search", service)
    dlg = remote.MaterialsProjectDialog()
    qtbot.addWidget(dlg)
    dlg._example("Si")
    qtbot.waitUntil(started.is_set)
    dlg._cancel_search.click()
    dlg._example("Si2")
    qtbot.waitUntil(lambda: stopped.is_set() and dlg._open.isEnabled())
    assert dlg._selection.material_id == "mp-100"


def test_retry_and_failed_page_keep_the_current_preview(qtbot, si_bulk, monkeypatch):
    offsets = []

    def service(query, offset, secret, cancel):
        offsets.append(offset)
        if len(offsets) == 1 or offset:
            raise MPError("network")
        return _page(si_bulk, more=True)

    monkeypatch.setattr(remote, "search", service)
    dlg = remote.MaterialsProjectDialog()
    qtbot.addWidget(dlg)
    assert dlg._body.currentIndex() == 0
    assert dlg._open.isHidden() and not dlg._starters.isHidden()
    dlg._example("Si")
    qtbot.waitUntil(lambda: not dlg._retry.isHidden())
    dlg._retry.click()
    qtbot.waitUntil(lambda: dlg._open.isEnabled())
    assert dlg._body.currentIndex() == 1
    dlg._results.setCurrentCell(1, 0)
    qtbot.waitUntil(lambda: dlg._open.isEnabled())
    data = dlg._preview._data
    dlg._results.setCurrentCell(1, 3)
    assert dlg._preview._data is data and not dlg._delay.isActive()
    dlg._next.click()
    qtbot.waitUntil(lambda: dlg._message.property("hintKind") == "error")
    assert offsets == [0, 0, 25]
    assert dlg._next.isEnabled() and dlg._open.isEnabled()
    assert dlg._preview._data is data and dlg._selection.material_id == "mp-101"


def test_neb_example_opens_both_endpoints_in_order(window, samples, monkeypatch):
    first, last = (samples / "06-neb" / "test" / direction / "POSCAR"
                   for direction in ("initial", "final"))
    original_dir = window._config.last_directory

    def choose_final(dlg):
        from vaspen.core.structure_info import inspect_structure
        dlg.inspection = inspect_structure(FileIO.read(last))
        dlg.path, dlg.final_path = first, last
        return 1

    monkeypatch.setattr(ExamplesDialog, "exec", choose_final)
    monkeypatch.setattr("vaspen.ui.library_actions.examples_dir", lambda: samples)
    window._library.open_examples()
    editor = window._generate_dialog
    assert editor and editor._poscar_panel.neb_mode
    assert Path(editor._poscar_panel.initial_source_path()) == first
    assert Path(editor._poscar_panel.final_source_path()) == last
    assert window._config.last_directory == original_dir
    assert np.allclose(window._structure.atoms.positions, FileIO.read(first).positions)
    editor.reject()


def test_key_is_optional_and_ephemeral(qtbot, si_bulk, monkeypatch):
    key = "J" * 32
    monkeypatch.delenv("MP_API_KEY", raising=False)
    dlg = remote.MaterialsProjectDialog()
    qtbot.addWidget(dlg)

    def supply_key():
        box = QApplication.activeModalWidget()
        entry = box.findChild(QLineEdit)
        assert entry.echoMode() == QLineEdit.Password
        entry.setText(key)
        box.accept()

    QTimer.singleShot(0, supply_key)
    dlg._change_access()
    assert dlg._key == key

    def fail(query, offset, secret, cancel):
        assert secret == key
        raise MPError("auth")

    monkeypatch.setattr(remote, "search", fail)
    dlg._example("Si")
    qtbot.waitUntil(lambda: dlg._query_edit.isEnabled())
    assert not dlg._open.isEnabled()
    assert key not in dlg._message.text()
    assert not any("mp_api" in k.casefold() for k in AppConfig().qt_settings().allKeys())
    dlg.reject()
    assert not dlg._key


def test_import_and_cif_leave_previous_file_intact(window, si_bulk, tmp_path, monkeypatch):
    old = tmp_path / "source.vasp"
    si_bulk.write(old, format="vasp")
    original = old.read_bytes()
    window._structure.load(old)
    record = _page(si_bulk).results[0]
    window._library._adopt(record.atoms, material_id=record.material_id)
    assert window._structure.filepath is None and window._structure.is_dirty
    assert window._default_save_name() == "mp-100.cif"
    assert not window._config.recent_files
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.No)
    assert not window._library._confirm()
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_: str(tmp_path))
    result = window._library._save_cif(record)
    assert result.name == "mp-100.cif"
    assert "Materials Project mp-100" in result.read_text()
    assert original == old.read_bytes()
    reread = FileIO.read(result)
    np.testing.assert_allclose(reread.cell.cellpar(), si_bulk.cell.cellpar(), atol=1e-5)
    assert len(reread) == len(si_bulk)
    assert window._library._save_cif(record) is None
    window._structure.load(old)
    assert window._structure.imported_id == ""


def test_independent_entry_points_and_language(window):
    assert window._library.materials in window._menu_file.actions()
    assert window._library.examples in window._menu_file.actions()
    assert window._library.materials is not window._library.examples
    window._switch_language("zh")
    assert "示例" in window._library.examples.text()
    assert window._welcome_page._mp.text() == "Materials Project"


def test_examples_save_redirects_to_a_copy(window, tmp_path, monkeypatch, si_bulk):
    target = tmp_path / "start.vasp"
    si_bulk.write(target, format="vasp")
    monkeypatch.setattr("vaspen.ui.library_actions.examples_dir", lambda: tmp_path)
    window._structure.load(target)
    saved = []
    monkeypatch.setattr(window, "_on_save_as", lambda: saved.append(True))
    window._on_save()
    assert saved


def test_source_id_survives_regeneration_without_private_data(
        window, tmp_path, si_bulk, monkeypatch):
    from vaspen.core.project import Project

    secret = "K" * 32
    monkeypatch.setenv("MP_API_KEY", secret)
    project = Project.create(tmp_path / "demo", "Test")
    window._adopt_project(project)
    entry = _page(si_bulk).results[0]
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_: str(tmp_path))
    path = window._library._save_cif(entry)
    window._library._adopt(entry.atoms, path, material_id=entry.material_id)
    window._on_generate_all()
    editor = window._generate_dialog
    assert editor._run_name_edit.text() == "scf-mp-100"
    monkeypatch.setattr(QMessageBox, "information", lambda *_: QMessageBox.Ok)
    editor._generate_btn.click()
    run = project.run_dir("001-scf-mp-100")
    project.update_run_parameters(run.name, {"preset": "scf"}, replace=True)
    record = json.loads((run / "run.json").read_text("utf-8"))
    assert record["materials_project_id"] == entry.material_id
    assert record["parameters"] == {"preset": "scf"}
    for file in [path, project.root / "project.json", run / "run.json", run / "POSCAR"]:
        text = file.read_text("utf-8")
        assert secret not in text and str(tmp_path) not in text
        assert "_mp_stability" not in text


def test_export_does_not_write_inputs_into_the_library(
        window, tmp_path, si_bulk, monkeypatch):
    path = tmp_path / "Si.vasp"
    si_bulk.write(path, format="vasp")
    window._structure.load(path)
    window._on_generate_all()
    monkeypatch.setattr("vaspen.core.examples.examples_dir", lambda: tmp_path)
    monkeypatch.setattr(QMessageBox, "warning", lambda *_: QMessageBox.Ok)
    assert not window._generate_dialog._export(tmp_path, {"POSCAR": "data"})
    assert not (tmp_path / "POSCAR").exists()
    window._generate_dialog.reject()
