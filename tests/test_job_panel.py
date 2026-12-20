"""Local execution UI checks with isolated process stand-ins."""

import sys
from pathlib import Path

from PySide6.QtWidgets import QMessageBox

from vaspen.core.project import Project
from vaspen.core.runner import launch_run
from vaspen.ui.bridge_server import LiveProjectRef
from vaspen.ui.job_panel import JobPanel, elapsed_text
from vaspen.ui.main_window import MainWindow


def test_job_rows_distinguish_directories_and_keep_latest_log(qtbot, tmp_path):
    panel = JobPanel()
    qtbot.addWidget(panel)
    assert elapsed_text(360001) == "100:00:01"
    jobs = []
    for pid in (1, 2):
        folder = tmp_path / str(pid) / "runs" / "001-scf"
        folder.mkdir(parents=True)
        (folder / "vasp.out").write_text("xyz" * 5000 + f"end {pid}")
        job = dict(run_id="001-scf", run_dir=str(folder), pid=pid,
                   elapsed_s=61.2, command=["vasp_std"], nproc=1)
        jobs.append(job)
        panel.update_job(job, focus=True, project_name=f"Project {pid}")
        panel.update_job({**job, "returncode": pid - 1})
    assert panel._list.topLevelItemCount() == 2
    assert panel._list.currentItem().text(2) == "00:01:01"
    assert panel._current()["returncode"] == 1
    assert len(panel._tail.toPlainText()) <= 8192
    assert panel._tail.toPlainText().endswith("end 2")
    assert not panel._stop.isEnabled()
    first = Path(jobs[0]["run_dir"])
    panel.select(first)
    assert panel._current()["pid"] == 1
    assert "Project 1" in panel._list.currentItem().text(0)
    assert panel._tail.toPlainText().endswith("end 1")
    panel.update_job({**jobs[0], "pid": 3}, focus=True)
    panel.update_job({**jobs[0], "returncode": 1})
    assert panel._current()["pid"] == 3
    assert panel._stop.isEnabled()
    assert not panel._activity.isHidden()
    panel.update_job({**jobs[0], "pid": 3, "returncode": 0})
    assert panel._activity.isHidden()
    panel.forget(first)
    assert panel._list.topLevelItemCount() == 1


def test_job_stop_after_switch_targets_original_project(qtbot, tmp_path, monkeypatch):
    win = MainWindow()
    qtbot.addWidget(win)
    projects = []
    for name in ("A", "B"):
        project = Project.create(tmp_path / name, name)
        project.add_run("scf", "scf", {}, "si", "test", "gui")
        projects.append(project)
    first, second = projects
    rid = "001-scf"
    for name in ("INCAR", "KPOINTS", "POTCAR", "POSCAR"):
        (first.run_dir(rid) / name).write_text("test")
    win._adopt_project(first)
    monkeypatch.setattr(win, "_ask_close_with_jobs", lambda _: "keep")
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.Yes)
    launch_run(first, rid, win._job_manager,
               [sys.executable, "-c", "import time; time.sleep(30)"],
               1, LiveProjectRef(win))
    try:
        win._adopt_project(second)
        assert not win._is_project_job(rid)
        win._dock_jobs.hide()
        win._jobs_label.click()
        assert not win._dock_jobs.isHidden()
        win._job_panel._stop.click()
        qtbot.waitUntil(lambda: win._job_panel._current().get("stopped") is True,
                        timeout=15000)
        assert win._job_panel._current()["returncode"] != 0
        assert first.run_entry(rid)["status"] == "failed"
        assert second.run_entry(rid)["status"] == "inputs-ready"
    finally:
        if win._job_manager.is_running(rid):
            win._job_manager.stop(rid)
