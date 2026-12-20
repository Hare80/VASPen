"""Regression tests for the shared calculation and file export window."""

from pathlib import Path

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog, QMessageBox

from vaspen.core.input_files import write_inputs
from vaspen.core.project import Project
from vaspen.core.structure import StructureModel
from vaspen.ui.generate_all_dialog import GenerateAllDialog
from vaspen.ui.main_window import MainWindow
from vaspen.utils.config import AppConfig


@pytest.fixture
def model(tmp_path, si_bulk):
    file = tmp_path / "POSCAR"
    si_bulk.write(file, format="vasp")
    state = StructureModel()
    state.load(file)
    AppConfig().last_directory = str(tmp_path)
    return state


@pytest.fixture
def project(tmp_path):
    return Project.create(tmp_path / "demo", "Demo")


@pytest.fixture
def window(qtbot):
    w = MainWindow()
    qtbot.addWidget(w)
    return w


def test_initial_name_tracks_presets_and_preserves_edits(qtbot, model, project):
    dlg = GenerateAllDialog(model, project_provider=lambda: project)
    qtbot.addWidget(dlg)
    assert dlg._run_name_edit.text() == "scf-Si2"
    assert "001-scf-si2" in dlg._destination_info.text()
    dlg._task_combo.setCurrentIndex(1)
    assert dlg._run_name_edit.text() == "opt-Si2"
    dlg._run_name_edit.setText("硅 弛豫 (111)")
    dlg._task_combo.setCurrentIndex(0)
    dlg._dest_folder_radio.setChecked(True)
    assert Path(dlg._dir_edit.text()).name == "scf-si2"
    dlg._dir_edit.setText("my-explicit-target")
    dlg._dest_project_radio.setChecked(True)
    dlg._task_combo.setCurrentIndex(1)
    assert dlg._run_name_edit.text() == "硅 弛豫 (111)"
    assert dlg._dir_edit.text() == "my-explicit-target"
    assert "001-硅-弛豫-111" in dlg._destination_info.text()
    dlg._reset_name.click()
    assert dlg._run_name_edit.text() == "opt-Si2"
    dlg._run_name_edit.clear()
    dlg._run_name_edit.editingFinished.emit()
    assert dlg._run_name_edit.text() == "opt-Si2"


def test_name_preview_is_actual_run_id(qtbot, model, project, monkeypatch):
    dlg = GenerateAllDialog(model, project_provider=lambda: project)
    qtbot.addWidget(dlg)
    dlg._run_name_edit.setText("Si / 带隙测试")
    name = project.next_run_id(dlg._run_name_edit.text())
    assert name in dlg._destination_info.text()
    monkeypatch.setattr(QMessageBox, "information", lambda *_: QMessageBox.Ok)
    dlg._generate_btn.click()
    assert (project.run_dir(name) / "POSCAR").is_file()
    assert Project.load(project.root).runs[0]["id"] == name


def test_welcome_starts_calculation_with_or_without_project(window, model, project,
                                                            monkeypatch):
    monkeypatch.setattr(QFileDialog, "getOpenFileName",
                        lambda *_: (model.filepath, ""))
    window._welcome_page._new_run.click()
    dlg = window._generate_dialog
    assert dlg._dest_folder_radio.isChecked()
    assert dlg._run_btn.isHidden()
    dlg._incar_panel._preview.setPlainText("ENCUT = 375")
    dlg._dest_project_radio.setChecked(True)
    assert not dlg._new_project_btn.isHidden()
    monkeypatch.setattr(QFileDialog, "getExistingDirectory",
                        lambda *_: str(project.root))
    dlg._open_project_btn.click()
    assert window._project.name == project.name
    assert not dlg._run_btn.isHidden()
    assert dlg._incar_panel.content() == "ENCUT = 375"
    assert "001-scf-si2" in dlg._destination_info.text()
    dlg.reject()


def test_cancel_structure_picker_does_not_create_empty_task(window, project, monkeypatch):
    window._adopt_project(project)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_: ("", ""))
    window._project_panel._new_run.click()
    assert window._generate_dialog is None
    assert not project.runs


def test_individual_export_and_run_share_same_draft(
        window, model, project, tmp_path, monkeypatch):
    window._structure.load(model.filepath)
    window._adopt_project(project)
    window._project_panel._new_run.click()
    dlg = window._generate_dialog
    assert dlg is not None
    raw = "ENCUT = 541\n# preserve this comment"
    dlg._incar_panel._preview.setPlainText(raw)
    dlg._run_name_edit.setText("Silicon 541")
    window._on_generate_kpoints()
    assert window._generate_dialog is dlg
    assert dlg._tabs.currentWidget() is dlg._kpoints_panel
    window._on_generate_incar()
    assert dlg._tabs.currentWidget() is dlg._incar_panel
    original_language = window._config.language
    try:
        window._switch_language("zh" if original_language == "en" else "en")
        assert dlg._incar_panel.content() == raw
        assert dlg._run_name_edit.text() == "Silicon 541"
    finally:
        window._switch_language(original_language)
    out = tmp_path / "INCAR"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: (str(out), ""))
    dlg._single_btn.click()
    assert out.read_bytes() == raw.encode()
    assert not project.runs
    assert window._generate_dialog is dlg
    monkeypatch.setattr(QMessageBox, "information", lambda *_: QMessageBox.Ok)
    dlg._generate_btn.click()
    folder = project.run_dir("001-silicon-541")
    assert (folder / "INCAR").read_bytes() == out.read_bytes()
    assert window._project_panel.selected_run() == "001-silicon-541"


@pytest.mark.parametrize("name", ["POSCAR", "KPOINTS", "INCAR", "POTCAR"])
def test_only_selected_file_is_saved(name, qtbot, model, project, tmp_path, monkeypatch):
    directory = tmp_path / "library" / "PBE.64" / "Si"
    directory.mkdir(parents=True)
    (directory / "POTCAR").write_text("test dataset")
    AppConfig().potcar_library_path = str(tmp_path / "library")
    dlg = GenerateAllDialog(model, project_provider=lambda: project)
    qtbot.addWidget(dlg)
    dlg.select_input(name)
    out = tmp_path / "one" / name
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: (str(out), ""))
    dlg._single_btn.click()
    assert sorted(out.parent.iterdir()) == [out]
    assert out.stat().st_size
    assert not project.runs


def test_active_run_cannot_be_overwritten_by_export(qtbot, project, model, monkeypatch):
    rid = project.add_run("scf", "scf", {}, "si", "hash", "gui")["id"]
    folder = project.run_dir(rid)
    project.set_run_status(rid, "running", source="executor")
    dlg = GenerateAllDialog(model, project_provider=lambda: project)
    qtbot.addWidget(dlg)
    warned = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *_: warned.append(True))
    assert not dlg._export(folder / "01", {"POSCAR": "no"}, single=True)
    assert warned and not (folder / "01").exists()


def test_export_rechecks_other_projects_after_confirmation(
        qtbot, project, model, tmp_path, monkeypatch):
    jobs = []
    dlg = GenerateAllDialog(model, project_provider=lambda: project, job_provider=lambda: jobs)
    qtbot.addWidget(dlg)
    other = tmp_path / "different-project" / "runs" / "012-scf"
    other.mkdir(parents=True)
    original = other / "INCAR"
    original.write_text("keep")

    def start_during_confirm(*_):
        jobs.append({"run_id": "012-scf", "run_dir": str(other)})
        return QMessageBox.Yes

    monkeypatch.setattr(QMessageBox, "question", start_during_confirm)
    monkeypatch.setattr(QMessageBox, "warning", lambda *_: QMessageBox.Ok)
    assert not dlg._export(other, {"INCAR": "new"})
    assert original.read_text() == "keep"


def test_export_poscar_does_not_redirect_subsequent_save(
        window, model, tmp_path, monkeypatch):
    window._structure.load(model.filepath)
    out = tmp_path / "copy.vasp"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: (str(out), ""))
    window._on_export_poscar()
    assert out.stat().st_size
    assert window._structure.filepath == model.filepath


def test_export_matches_the_open_poscar_tab(window, model, tmp_path, monkeypatch):
    window._structure.load(model.filepath)
    window._on_generate_all()
    dlg = window._generate_dialog
    dlg._poscar_panel._coord_combo.setCurrentIndex(1)
    dlg.select_input("KPOINTS")
    out = tmp_path / "copy.vasp"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: (str(out), ""))
    window._on_export_poscar()
    assert "Cartesian" in out.read_text()
    assert window._generate_dialog is dlg
    dlg.reject()


def test_overwrite_cancel_leaves_old_inputs(qtbot, tmp_path, model, monkeypatch):
    dlg = GenerateAllDialog(model)
    qtbot.addWidget(dlg)
    dlg._dir_edit.setText(str(tmp_path))
    before = (tmp_path / "POSCAR").read_bytes()
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.No)
    dlg._generate_btn.click()
    assert (tmp_path / "POSCAR").read_bytes() == before
    assert not (tmp_path / "INCAR").exists()


def test_folder_export_rolls_back_previous_inputs_on_disk_failure(tmp_path, monkeypatch):
    import os
    (tmp_path / "INCAR").write_bytes(b"old\r\n")
    replace = os.replace

    def fail(source, target):
        if Path(target).name == "KPOINTS":
            raise OSError("busy")
        return replace(source, target)

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="busy"):
        write_inputs(tmp_path, {"INCAR": "updated", "POSCAR": "new", "KPOINTS": "new"})
    assert (tmp_path / "INCAR").read_bytes() == b"old\r\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["INCAR"]


def test_project_export_does_not_publish_failed_run(tmp_path, project, monkeypatch):
    real = Path.write_text

    def fail(path, *args, **kwargs):
        if path.name == "POSCAR":
            raise OSError("insufficient disk space")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", fail)
    with pytest.raises(OSError, match="disk space"):
        project.add_run("scf", "scf", {}, "si", "hash", "gui",
                        inputs={"INCAR": "valid", "POSCAR": "error"})
    assert not project.runs
    assert not Project.load(project.root).runs
    assert not list((project.root / "runs").iterdir())


def test_export_rejects_invalid_relative_path(tmp_path):
    with pytest.raises(ValueError):
        write_inputs(tmp_path / "out", {"../INCAR": "unsafe"})
    assert not (tmp_path / "INCAR").exists()


def test_workspace_visibility_respects_dock_choices(window, model, qtbot):
    window.show()
    qtbot.waitUntil(window.isVisible)
    assert not window._dock_structure.isVisible()
    window._structure.load(model.filepath)
    assert window._dock_structure.isVisible()
    window._dock_measure.close()
    window._show_workspace(False)
    window._show_workspace(True)
    assert not window._dock_measure.isVisible()
    assert window._dock_structure.isVisible()
    assert window._project_panel._new_run.isVisible()
    assert Qt.ToolButtonIconOnly == window._edit_buttons[0].toolButtonStyle()
