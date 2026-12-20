"""End-to-end UI checks using synthetic structures and temporary recent files."""

import numpy as np
import pytest
from ase.build import bulk, fcc111, molecule
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialogButtonBox, QFileDialog

from vaspen.core.project import Project
from vaspen.core.structure import StructureModel
from vaspen.ui.main_window import MainWindow
from vaspen.ui.periodic_wrap_dialog import PeriodicWrapDialog
from vaspen.ui.rebox_dialog import ReBoxDialog
from vaspen.ui.structure_picker import StructurePickerDialog


@pytest.fixture
def window(qtbot):
    w = MainWindow()
    qtbot.addWidget(w)
    return w


def test_recent_files_and_projects_fade_and_return(window, tmp_path, qtbot):
    file = tmp_path / "example.xyz"
    project = tmp_path / "case"
    project.mkdir()
    window._config.add_recent_file(str(file))
    window._config.add_recent_project(str(project))
    window._update_recent_ui()
    window._update_recent_projects_menu()
    page = window._welcome_page
    page.set_recent_projects([str(project)])

    def menu_enabled():
        # Translation changes rebuild QMenus and invalidate action objects.
        return (window._recent_menu.actions()[0].isEnabled(),
                window._recent_projects_menu.actions()[0].isEnabled())

    qtbot.waitUntil(lambda: menu_enabled() == (False, False))
    window._update_recent_menu()
    window._update_recent_projects_menu()
    assert menu_enabled() == (False, False)
    file_item = page._recent_list.item(0)
    project_item = page._project_list.item(0)
    assert not file_item.flags() & Qt.ItemIsEnabled
    assert not project_item.flags() & Qt.ItemIsEnabled
    assert file_item.foreground().style() == Qt.SolidPattern
    assert file_item.data(Qt.AccessibleDescriptionRole)
    file_item.setSelected(True)
    assert not page._open_btn.isEnabled()
    opened = []
    page.open_file_requested.connect(opened.append)
    page.open_project_requested.connect(opened.append)
    page._on_item_activated(file_item)
    page._on_project_activated(project_item)
    assert not opened and window._config.recent_files == [str(file)]
    file.write_text("1\n\nH 0 0 0\n")
    Project.create(project, "case")
    page.refresh_paths()
    qtbot.waitUntil(lambda: menu_enabled() == (True, True))
    file_item = page._recent_list.item(0)
    project_item = page._project_list.item(0)
    assert file_item.flags() & Qt.ItemIsEnabled and project_item.flags() & Qt.ItemIsEnabled
    assert file_item.foreground().style() == Qt.NoBrush
    assert file_item.toolTip() == str(file)
    page._on_item_activated(file_item)
    assert opened == [str(file)]


def test_registered_missing_structure_is_not_opened(window, qtbot, tmp_path, si_bulk):
    source = tmp_path / "Si.vasp"
    si_bulk.write(source, format="vasp")
    p = Project.create(tmp_path / "example", "case")
    entry = p.add_structure(source)
    local = p.structure_path(entry["id"])
    local.unlink()
    window._adopt_project(p)
    tree = window._project_panel._tree
    qtbot.waitUntil(lambda: tree.topLevelItem(0).child(0).isDisabled())
    chooser = StructurePickerDialog(p)
    qtbot.addWidget(chooser)
    assert not chooser._buttons.button(QDialogButtonBox.Ok).isEnabled()
    assert chooser.selected_structure_path() is None
    local.write_bytes(source.read_bytes())
    window._project_panel.refresh_availability()
    qtbot.waitUntil(lambda: not tree.topLevelItem(0).child(0).isDisabled())


def test_wrap_action_moves_images_without_resizing(window, si_bulk):
    atom = si_bulk.copy()
    atom.positions[0] += atom.cell[1]
    window._structure.load_atoms(atom.copy())
    assert window.act_wrap_atoms in window._menu_tools.actions()
    assert window._dock_jobs.toggleViewAction() in window._menu_calc.actions()
    assert window.act_wrap_atoms.isEnabled()
    window.act_wrap_atoms.trigger()
    assert np.allclose(window._structure.positions, si_bulk.positions)
    assert np.allclose(window._structure.cell, atom.cell)
    window._structure.undo()
    assert np.allclose(window._structure.positions, atom.positions)


def test_molecule_dialog_validates_custom_sizes_before_commit(qtbot):
    src = molecule("CO2")
    before = src.positions.copy()
    dlg = PeriodicWrapDialog(atoms=src)
    qtbot.addWidget(dlg)
    dlg._shape.setCurrentIndex(1)
    assert np.ptp(dlg.result_atoms.cell.lengths()) == pytest.approx(0.)
    dlg._shape.setCurrentIndex(2)
    dlg._lengths[2].setValue(.1)
    assert not dlg._ok.isEnabled() and dlg.result_atoms is None
    for n, spin in enumerate(dlg._lengths):
        spin.setValue(10. + n)
    dlg._on_accept()
    assert np.allclose(dlg.result_atoms.cell.lengths(), [10., 11., 12.])
    assert np.allclose(src.positions, before)


def test_film_preview_and_cancel_leave_model_untouched(qtbot):
    atoms = fcc111("Cu", (2, 2, 4), a=3.61, vacuum=12.)
    model = StructureModel(atoms.copy())
    dlg = ReBoxDialog(model)
    qtbot.addWidget(dlg)
    dlg._vacuum_spin.setValue(18.)
    assert dlg._axis.currentData() == 2 and dlg._axis.count() == 1
    assert "24.00" in dlg._summary.text() and "9.00" in dlg._summary.text()
    assert np.ptp(dlg._candidate.positions[:, 2]) + 18. == pytest.approx(
        dlg._candidate.cell[2, 2])
    dlg.reject()
    assert dlg.result_atoms is None and not model.can_undo
    assert np.array_equal(model.positions, atoms.positions)


def test_cut_from_external_slab_requires_source_then_reuses_it(
        window, qtbot, tmp_path, monkeypatch):
    src = fcc111("Cu", (3, 3, 4), a=3.61, vacuum=12., periodic=True)
    window._structure.load_atoms(src.copy())
    window._on_surface()
    dlg = window._surface_dialog
    assert dlg._bulk is None and not dlg._busy and not dlg._ok_button.isEnabled()
    assert dlg._parameters.isHidden() and "24.00" in dlg._source_note.text()
    ref = tmp_path / "Cu.vasp"
    bulk("Cu", "fcc", a=3.61, cubic=True).write(ref, format="vasp")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_args, **_kw: (str(ref), ""))
    dlg._choose_bulk.click()
    qtbot.waitUntil(lambda: not dlg._busy and dlg._ok_button.isEnabled(), timeout=8000)
    assert len(dlg._bulk) == 4
    dlg._ok_button.click()
    assert window._structure.bulk_reference is not None
    assert len(window._structure.bulk_reference) == 4
    window._on_surface()
    again = window._surface_dialog
    again._k_spin.setValue(0)
    again._l_spin.setValue(0)
    qtbot.waitUntil(lambda: not again._debounce.isActive() and
                    not again._busy and again._ok_button.isEnabled(), timeout=8000)
    slab = again._displayed_atoms()
    assert slab.cell[2, 2] < 30
    assert slab.cell[2, 2] - np.ptp(slab.positions[:, 2]) == pytest.approx(15.)
    again.reject()
    window._structure.undo()
    assert window._structure.bulk_reference is None
    assert np.allclose(window._structure.positions, src.positions)


def test_film_vacuum_shortcut_restores_editor_first(window, qtbot, monkeypatch):
    src = fcc111("Cu", (2, 2, 4), a=3.61, vacuum=12.)
    window._structure.load_atoms(src)
    calls = []
    monkeypatch.setattr(window, "_on_rebox", lambda: calls.append(window._surface_dialog))
    window._on_surface()
    window._surface_dialog._adjust.click()
    assert calls == [None] and window.act_rebox.isEnabled()
