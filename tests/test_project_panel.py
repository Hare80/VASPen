"""Tests for the project panel and MainWindow project wiring (§7.15)."""

from pathlib import Path

import pytest
from ase.build import bulk
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMessageBox

from vaspen.core.project import Project
from vaspen.ui.main_window import MainWindow
from vaspen.ui.project_panel import ProjectPanel


@pytest.fixture
def window(qtbot):
    w = MainWindow()
    qtbot.addWidget(w)
    return w


@pytest.fixture
def project(tmp_path):
    proj = Project.create(tmp_path / "proj", "Panel Demo")
    f = tmp_path / "Fe.vasp"
    bulk("Fe").write(f, format="vasp")
    proj.add_structure(f, metadata={"formula": "Fe"})
    proj.add_run("scf", "scf", {"preset": "scf", "kpoints_mode": "automatic", "kpoints_params": {"k_spacing": 0.04}, "functional": "PBE"}, "fe", "sha256:x", "gui")
    return proj


def _run_items(panel: ProjectPanel):
    root = panel._tree.topLevelItem(1)  # Runs group
    return [root.child(i).text(0) for i in range(root.childCount())]


def test_window_has_project_dock_and_menu(window):
    assert window._dock_project.objectName() == "dock_project"
    texts = [a.text() for a in window._menu_file.actions()]
    assert any("Project" in t for t in texts)  # new/open/close actions
    assert window._project is None


def test_adopt_project_refreshes_panel_and_recents(window, project):
    window._adopt_project(project)
    assert window._project_panel._header.text() == "Panel Demo"
    assert window._config.recent_projects == [str(project.root)]
    structs = window._project_panel._tree.topLevelItem(0)
    assert structs.childCount() == 1
    assert _run_items(window._project_panel) == ["001-scf"]


def test_panel_double_click_opens_structure(window, project, qtbot):
    window._adopt_project(project)
    panel = window._project_panel
    structs = panel._tree.topLevelItem(0)
    item = structs.child(0)
    item.setSelected(True)
    seen = []
    panel.structure_open_requested.connect(seen.append)
    panel._on_double_clicked(item, 0)
    assert seen and seen[0].endswith("Fe.vasp")
    # wired into the main window's open path
    qtbot.wait(50)
    assert window._structure.n_atoms == 1


def test_run_status_change_updates_project(window, project):
    window._adopt_project(project)
    window._on_run_status_change("001-scf", "submitted")
    assert project.run_entry("001-scf")["status"] == "submitted"
    assert _run_items(window._project_panel) == ["001-scf"]
    # statuses render in the tree's second column
    runs_root = window._project_panel._tree.topLevelItem(1)
    assert runs_root.child(0).text(1) == "submitted"


def test_manual_done_without_outputs_blocked_with_box(
        window, project, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    warned = []
    monkeypatch.setattr(
        "vaspen.ui.main_window.QMessageBox.warning",
        staticmethod(lambda *a, **k: warned.append(a) or QMessageBox.Ok))
    window._adopt_project(project)
    window._on_run_status_change("001-scf", "done")
    assert warned  # core refused; the panel-menu path shows a box
    assert project.run_entry("001-scf")["status"] == "inputs-ready"


def test_close_project_clears_panel(window, project):
    window._adopt_project(project)
    window._on_close_project()
    assert window._project is None
    assert window._project_panel._project is None


def test_add_current_structure_guard(window):
    window._adopt_project(Project.create(
        window._config.last_directory or ".", "x")) \
        if False else None
    # no project / empty model → silent no-op
    window._on_add_current_structure()
    assert window._project is None


def test_run_parameters_menu_signal(window, project, monkeypatch):
    """The panel signal opens the RunDialog wired to the right run
    (fake the modal — a real exec() would block the test)."""
    opened = []

    class _FakeRunEditor:
        DialogCode = 1  # Accepted

        def __init__(self, project, run_id, parent=None):
            opened.append(run_id)

        def exec(self):
            return self.DialogCode

    monkeypatch.setattr(
        "vaspen.ui.run_editor.RunEditorDialog", _FakeRunEditor)
    window._adopt_project(project)
    panel = window._project_panel
    panel.run_parameters_requested.emit("001-scf")
    assert opened == ["001-scf"]
    # accepted → the panel resynced via _sync_project_tools (the
    # bridge-specific PROJECT_REF rebind is covered in test_bridge.py)


def test_run_tooltip_shows_parameters(window, project):
    window._adopt_project(project)
    panel = window._project_panel
    tooltip = panel._run_tooltip("001-scf")
    assert "preset: scf" in tooltip
    assert "functional: PBE" in tooltip


def test_run_expands_to_file_tree(window, project):
    window._adopt_project(project)
    panel = window._project_panel
    runs_root = panel._tree.topLevelItem(1)
    run_item = runs_root.child(0)
    # add_run wrote run.json; the tree lists it as a file child
    files = [run_item.child(i).text(0)
             for i in range(run_item.childCount())]
    assert "run.json" in files
    child = next(c for c in (run_item.child(i) for i in
                             range(run_item.childCount()))
                 if c.text(0) == "run.json")
    assert child.data(0, Qt.ItemDataRole.UserRole) == "run-file"


def test_run_file_double_click_routes_by_kind(window, project, qtbot):
    window._adopt_project(project)
    panel = window._project_panel
    runs_root = panel._tree.topLevelItem(1)
    run_item = runs_root.child(0)
    json_child = next(c for c in (run_item.child(i) for i in
                                  range(run_item.childCount()))
                      if c.text(0) == "run.json")
    seen = []
    panel.file_open_requested.connect(seen.append)
    panel._on_double_clicked(json_child, 0)  # run.json → text viewer
    assert seen and seen[0].endswith("run.json")


def test_delete_run_menu_flow(window, project, monkeypatch):
    window._adopt_project(project)
    panel = window._project_panel
    run_dir = project.run_dir("001-scf")
    asked = []
    monkeypatch.setattr(
        "vaspen.ui.project_panel.QMessageBox.question",
        staticmethod(lambda *a, **k: asked.append(True) or QMessageBox.Yes))
    deleted = []
    panel.run_deleted.connect(deleted.append)
    panel._on_delete_run("001-scf")
    assert asked
    assert project.runs == []
    assert not run_dir.exists()
    assert deleted == ["001-scf"]


def test_delete_run_declined_keeps_run(window, project, monkeypatch):
    window._adopt_project(project)
    panel = window._project_panel
    monkeypatch.setattr(
        "vaspen.ui.project_panel.QMessageBox.question",
        staticmethod(lambda *a, **k: QMessageBox.No))
    panel._on_delete_run("001-scf")
    assert project.runs  # still registered


def test_delete_active_run_refused(window, project, monkeypatch):
    window._adopt_project(project)
    project.set_run_status("001-scf", "submitted")
    warned = []
    monkeypatch.setattr(
        "vaspen.ui.project_panel.QMessageBox.warning",
        staticmethod(lambda *a, **k: warned.append(True) or QMessageBox.Ok))
    window._project_panel._on_delete_run("001-scf")
    assert warned
    assert project.runs  # untouched


def test_run_local_review_from_panel_and_menu(window, project, monkeypatch):
    """The same preflight opens even with no configured installation."""
    from vaspen.ui.local_run_dialog import LocalRunDialog

    inspected = []

    def review(dialog):
        inspected.append(dialog._run_dir)
        assert not dialog._submit.isEnabled()
        assert "INCAR" in dialog._inputs.text()
        assert dialog._home.text() == ""
        return 0

    monkeypatch.setattr(LocalRunDialog, "exec", review)
    window._adopt_project(project)
    panel = window._project_panel
    assert panel.selected_run() == "001-scf"
    panel._submit.click()
    window.act_run_local.trigger()
    panel.run_local_requested.emit("001-scf")
    assert inspected == [project.run_dir("001-scf")] * 3
    assert not window._job_manager.jobs()
    assert project.run_entry("001-scf")["status"] == "inputs-ready"


def test_run_local_launch_and_exit(window, project, qtbot, monkeypatch, tmp_path):
    """GUI-only mode (bridge disabled) must still persist and display exit."""
    import sys
    from vaspen.core import runner
    from vaspen.ui.local_run_dialog import LocalRunDialog

    window._adopt_project(project)
    folder = project.run_dir("001-scf")
    for name in ("INCAR", "KPOINTS", "POTCAR", "POSCAR"):
        (folder / name).write_text("test")
    window._config.vasp_home = str(tmp_path)
    monkeypatch.setattr(runner, "build_command", lambda *_: [
        sys.executable, "-c", "import time; print('live', flush=True); time.sleep(.6); print('end')"])
    monkeypatch.setattr(LocalRunDialog, "exec", lambda self: self._submit.isEnabled())
    monkeypatch.setattr(window, "_ask_close_with_jobs", lambda *_: "keep")
    window._project_panel._submit.click()
    assert project.run_entry("001-scf")["status"] == "running"
    assert not window._dock_jobs.isHidden()
    assert not window.act_run_local.isEnabled()
    assert window._job_panel._stop.isEnabled()
    assert window._project_panel._output.isEnabled()
    qtbot.waitUntil(lambda: (folder / "vasp.out").stat().st_size > 0, timeout=10000)
    window._refresh_jobs_chip()
    assert "live" in window._job_panel._tail.toPlainText()
    qtbot.waitUntil(lambda: window._job_panel._current().get("returncode") == 0)
    assert "end" in window._job_panel._tail.toPlainText()
    assert not window._job_panel._stop.isEnabled()
    assert window.act_run_local.isEnabled()
    assert window._jobs_chip.isHidden()
    assert project.run_entry("001-scf")["status"] == "done"
    assert Project.load(project.root).run_entry("001-scf")["status"] == "done"
    assert window._project_panel.selected_run() == "001-scf"


def test_menu_swaps_run_for_stop(window, project, monkeypatch):
    from PySide6.QtWidgets import QMenu

    window._adopt_project(project)
    panel = window._project_panel
    actions = []
    class _InspectMenu(QMenu):
        def exec(self, *_):
            actions.extend(self.actions())

    monkeypatch.setattr("vaspen.ui.project_panel.QMenu", _InspectMenu)
    panel._tree.setCurrentItem(panel._tree.topLevelItem(1).child(0))
    pos = panel._tree.visualItemRect(panel._tree.currentItem()).center()
    panel.set_job_running_predicate(lambda rid: True)
    panel._on_context_menu(pos)
    assert any(a.text() == panel.tr("Stop Job") for a in actions)
    assert not next(a for a in actions if a.text() == panel.tr("Set Status")).isEnabled()
    actions.clear()
    panel.set_job_running_predicate(lambda rid: False)
    panel._on_context_menu(pos)
    assert any(a.text() == panel.tr("Run Locally…") for a in actions)


def test_refresh_preserves_expansion_and_selection(window, project):
    window._adopt_project(project)
    panel = window._project_panel
    runs_root = panel._tree.topLevelItem(1)
    run_item = runs_root.child(0)
    run_item.setExpanded(True)
    run_item.setSelected(True)
    panel.refresh()
    runs_root = panel._tree.topLevelItem(1)
    assert runs_root.child(0).isExpanded()
    assert runs_root.child(0).isSelected()


def test_live_refresh_shows_new_files_while_running(window, project,
                                                    monkeypatch):
    class _FakeManager:
        @staticmethod
        def jobs():
            return [{"run_id": "001-scf", "pid": 42, "elapsed_s": 2, "nproc": 1,
                     "run_dir": str(project.run_dir("001-scf")), "command": ["vasp_std"]}]
        @staticmethod
        def stop(run_id):
            return True
        @staticmethod
        def is_running(run_id, *, run_dir=None):
            return True

    asked = []
    monkeypatch.setattr(window, "_ask_close_with_jobs",
                        lambda n: asked.append(n) or "keep")
    monkeypatch.setattr(window, "_job_manager", _FakeManager)
    window._adopt_project(project)
    (project.run_dir("001-scf") / "OSZICAR").write_text("...",
                                                       encoding="utf-8")
    window._last_live_refresh = 0.0  # force the live beat
    window._refresh_jobs_chip()
    files = [window._project_panel._tree.topLevelItem(1)
             .child(0).child(i).text(0)
             for i in range(window._project_panel._tree
                            .topLevelItem(1).child(0).childCount())]
    assert "OSZICAR" in files  # new output visible without a click
    # teardown closes the window; with the fake manager still attached
    # (monkeypatch undo order), closeEvent must not open a live modal
    assert asked == []


def test_output_is_text_and_file_selection_survives_refresh(window, project, monkeypatch):
    panel = window._project_panel
    folder = project.run_dir("001-scf")
    (folder / "vasp.out").write_text("output")
    window._adopt_project(project)
    opened = []
    panel.file_open_requested.disconnect(window._on_open_text_file)
    panel.file_open_requested.connect(opened.append)
    row = panel._tree.topLevelItem(1).child(0)
    row.setExpanded(True)
    item = next(row.child(i) for i in range(row.childCount())
                if row.child(i).text(0) == "vasp.out")
    panel._tree.setCurrentItem(item)
    panel._on_double_clicked(item, 0)
    assert opened == [str(folder / "vasp.out")]
    project.set_run_status("001-scf", "failed")
    panel.refresh()
    assert panel._tree.currentItem().text(0) == "vasp.out"
    assert panel.selected_run() == "001-scf"
    (folder / "OUTCAR").touch()
    panel.refresh_live({"001-scf"})
    assert panel._tree.currentItem().text(0) == "vasp.out"
