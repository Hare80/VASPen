"""Local launch review uses disposable files and never executes VASP."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QFileDialog

from vaspen.core import runner
from vaspen.core.project import Project
from vaspen.ui.local_run_dialog import LocalRunDialog
from vaspen.utils.config import AppConfig

_SUFFIX = ".exe" if sys.platform == "win32" else ""


@pytest.fixture
def project(tmp_path):
    project = Project.create(tmp_path / "model", "Cu surface")
    project.add_run("scf", "scf", {}, "Cu", "sha256:x", "gui")
    folder = project.run_dir("001-scf")
    for name in ("INCAR", "POSCAR", "KPOINTS", "POTCAR"):
        (folder / name).write_text("test\n", encoding="utf-8")
    return project


@pytest.fixture
def config(tmp_path):
    home = tmp_path / "VASP install"
    (home / "bin").mkdir(parents=True)
    for name in ("vasp_std", "vasp_gam", "mpiexec"):
        (home / "bin" / (name + _SUFFIX)).touch()
    cfg = AppConfig()
    cfg.vasp_home = str(home)
    cfg.vasp_nproc = 8
    return cfg


@pytest.fixture
def dialog(qtbot, project, config):
    dlg = LocalRunDialog(project, "001-scf", config)
    qtbot.addWidget(dlg)
    return dlg


def test_review_changes_are_per_launch(dialog, config):
    assert dialog.nproc == 8
    assert dialog.executable == "vasp_std"
    dialog._variant.setCurrentText("vasp_gam")
    dialog._ranks.setValue(3)
    dialog._submit.click()
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert dialog.command == runner.build_command(config.vasp_home, "vasp_gam", 3)
    assert dialog.nproc == 3
    assert config.vasp_nproc == 8
    assert config.vasp_executable == "vasp_std"


def test_choose_installation_and_fix_missing_executable(
        qtbot, project, config, monkeypatch):
    home = config.vasp_home
    config.vasp_home = ""
    dlg = LocalRunDialog(project, "001-scf", config)
    qtbot.addWidget(dlg)
    assert not dlg._submit.isEnabled()
    dlg._variant.setCurrentText("vasp_ncl")
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args: home)
    dlg._browse()
    assert not dlg._submit.isEnabled()
    assert "vasp_ncl" in dlg._mode.text()
    dlg._variant.setCurrentText("vasp_std")
    assert dlg._submit.isEnabled()
    assert dlg.vasp_home == home
    dlg.reject()
    assert config.vasp_home == ""


def test_serial_fallback_must_be_reviewed(dialog, config):
    mpi = Path(config.vasp_home) / "bin" / ("mpiexec" + _SUFFIX)
    mpi.unlink()
    dialog._submit.click()  # MPI disappeared while the dialog was open
    assert dialog.result() != QDialog.DialogCode.Accepted
    assert len(dialog.command) == dialog.nproc == dialog._ranks.value() == 1
    assert not dialog._ranks.isEnabled()
    assert "mpiexec" in dialog._mode.text()
    mpi.touch()
    dialog._refresh()
    assert dialog.nproc == dialog._ranks.value() == 8
    assert dialog._ranks.isEnabled()


def test_missing_input_blocks_submission_until_repaired(dialog, project):
    potential = project.run_dir("001-scf") / "POTCAR"
    potential.write_bytes(b"")
    dialog._submit.click()
    assert dialog.result() != QDialog.DialogCode.Accepted
    assert not dialog._submit.isEnabled()
    assert "POTCAR" in dialog._inputs.text()
    potential.write_bytes(b"restored")
    dialog._retry.click()
    assert dialog._submit.isEnabled()


@pytest.mark.parametrize("output", ["vasp.out", "OUTCAR", "01/OSZICAR"])
def test_new_outputs_require_a_second_click(dialog, project, output):
    path = project.run_dir("001-scf") / output
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(b"previous results")
    dialog._submit.click()
    assert dialog.result() != QDialog.DialogCode.Accepted
    assert dialog._output.property("hintKind") == "warn"
    assert "vasp.out" in dialog._output.text()
    assert not dialog._submit.isDefault()
    dialog._submit.click()
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert path.read_bytes() == b"previous results"


def test_existing_outputs_prevent_accidental_enter(qtbot, project, config):
    (project.run_dir("001-scf") / "vasp.out").touch()
    dlg = LocalRunDialog(project, "001-scf", config)
    qtbot.addWidget(dlg)
    dlg.show()
    qtbot.keyClick(dlg._home, Qt.Key.Key_Return)
    assert dlg.isVisible()
    assert not dlg._submit.isDefault()
    dlg._submit.click()
    assert dlg.result() == QDialog.DialogCode.Accepted
