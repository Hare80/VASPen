"""Tests for the local VASP execution backend (§7.17).

No real VASP installation is ever referenced: command building is
checked against dummy FILES (existence only) and lifecycle tests
spawn ``sys.executable -c`` stand-ins.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from vaspen.core.project import Project
from vaspen.core.runner import (
    STDOUT_NAME,
    JobManager,
    build_command,
    finish_job,
    launch_run,
    missing_inputs,
)

_EXE = ".exe" if sys.platform == "win32" else ""


def _fake_install(tmp_path: Path, *, with_mpi: bool = True) -> Path:
    """Dummy installation root: bin/ with empty marker 'executables'."""
    root = tmp_path / "vasp"
    bin_dir = root / "bin"
    bin_dir.mkdir(parents=True)
    for variant in ("vasp_std", "vasp_gam", "vasp_ncl"):
        (bin_dir / f"{variant}{_EXE}").write_bytes(b"")
    if with_mpi:
        (bin_dir / f"mpiexec{_EXE}").write_bytes(b"")
    return root


# ----------------------------------------------------------------------
# build_command
# ----------------------------------------------------------------------


def test_build_command_msmpi_shape(tmp_path):
    root = _fake_install(tmp_path)
    command = build_command(root, "vasp_std", 6)
    assert command[0].endswith(f"mpiexec{_EXE}")
    assert command[1:3] == ["-n", "6"]
    joined = " ".join(command)
    for pin in ("OMP_NUM_THREADS 1", "OPENBLAS_NUM_THREADS 1",
                "OMP_DYNAMIC FALSE", "OMP_MAX_ACTIVE_LEVELS 1"):
        assert pin in joined
    assert command[-1].endswith(f"vasp_std{_EXE}")
    # everything resolves inside the given root — no machine paths
    assert str(root) in command[-1]


def test_build_command_serial_fallback_without_mpi(tmp_path):
    root = _fake_install(tmp_path, with_mpi=False)
    command = build_command(root, "vasp_gam", 4)
    assert len(command) == 1
    assert command[0].endswith(f"vasp_gam{_EXE}")


def test_build_command_missing_exe_raises(tmp_path):
    root = tmp_path / "partial"
    (root / "bin").mkdir(parents=True)
    (root / "bin" / f"vasp_std{_EXE}").write_bytes(b"")
    with pytest.raises(FileNotFoundError, match="Preferences"):
        build_command(root, "vasp_ncl", 4)  # only vasp_std exists


def test_build_command_validates_arguments(tmp_path):
    root = _fake_install(tmp_path)
    with pytest.raises(ValueError, match="vasp_std"):
        build_command(root, "vasp_magic", 4)
    with pytest.raises(ValueError, match="nproc"):
        build_command(root, "vasp_std", 0)


# ----------------------------------------------------------------------
# JobManager lifecycle (sys.executable stand-ins)
# ----------------------------------------------------------------------


def _python_command(code: str) -> list[str]:
    return [sys.executable, "-c", code]


def test_calculation_does_not_inherit_mp_credentials(tmp_path, monkeypatch):
    from vaspen.core.runner import _spawn

    for key in ("MP_API_KEY", "PMG_MAPI_KEY"):
        monkeypatch.setenv(key, "X" * 32)
    command = _python_command(
        "import os, sys\n"
        "sys.exit(int(any(k in os.environ for k in ('MP_API_KEY', 'PMG_MAPI_KEY'))))")
    proc = _spawn(tmp_path, command)
    assert proc.wait(timeout=15) == 0
    assert os.environ["MP_API_KEY"] == "X" * 32


def test_job_exit_zero_and_callback(tmp_path):
    manager = JobManager()
    seen = []
    info = manager.start("001-x", tmp_path, _python_command("pass"),
                         on_exit=lambda rid, rc: seen.append((rid, rc)))
    assert info["run_id"] == "001-x"
    assert info["pid"] > 0
    deadline = time.time() + 10
    while manager.is_running("001-x") and time.time() < deadline:
        time.sleep(0.05)
    assert seen == [("001-x", 0)]
    assert manager.jobs() == []


def test_job_exit_nonzero_and_vasp_out(tmp_path):
    manager = JobManager()
    seen = []
    manager.start("002-x", tmp_path,
                  _python_command("print('banner'); raise SystemExit(3)"),
                  on_exit=lambda rid, rc: seen.append(rc))
    deadline = time.time() + 10
    while manager.is_running("002-x") and time.time() < deadline:
        time.sleep(0.05)
    assert seen == [3]
    out = (tmp_path / STDOUT_NAME).read_text("utf-8")
    assert "banner" in out  # stdout AND stderr land in vasp.out


def test_job_duplicate_refused(tmp_path):
    manager = JobManager()
    manager.start("003-x", tmp_path,
                  _python_command("import time; time.sleep(5)"))
    try:
        with pytest.raises(RuntimeError, match="already"):
            manager.start("003-x", tmp_path, _python_command("pass"))
    finally:
        assert manager.stop("003-x") == (True, None)
    deadline = time.time() + 10
    while manager.is_running("003-x") and time.time() < deadline:
        time.sleep(0.05)


def test_stop_terminates_tree_and_reports_failure(tmp_path):
    manager = JobManager()
    seen = []
    manager.start("004-x", tmp_path,
                  _python_command("import time; time.sleep(60)"),
                  on_exit=lambda rid, rc: seen.append(rc))
    assert manager.stop("004-x") == (True, None)
    deadline = time.time() + 10
    while manager.is_running("004-x") and time.time() < deadline:
        time.sleep(0.05)
    assert not manager.is_running("004-x")
    assert seen and seen[0] != 0  # killed → failed


def test_stop_unknown_run_returns_false():
    ok, reason = JobManager().stop("ghost")
    assert ok is False and reason


# ----------------------------------------------------------------------
# finish_job
# ----------------------------------------------------------------------


class _Ref:
    def __init__(self, project):
        self._project = project

    def get(self):
        return self._project


def test_finish_job_writes_status(tmp_path):
    project = Project.create(tmp_path / "proj", "T")
    project.add_run("r", "scf", {}, "s", "sha256:x", "gui")
    ref = _Ref(project)
    finish_job("001-r", 0, ref)
    assert project.run_entry("001-r")["status"] == "done"
    finish_job("001-r", 2, ref)
    assert project.run_entry("001-r")["status"] == "failed"


def test_finish_job_tolerates_deleted_run_and_no_project(tmp_path):
    project = Project.create(tmp_path / "proj", "T")
    finish_job("999-ghost", 0, _Ref(project))  # unknown run — silent
    finish_job("001-x", 0, _Ref(None))  # no project — silent


def test_stop_reports_failure_when_kill_is_ineffective(tmp_path,
                                                        monkeypatch):
    """A taskkill that silently fails must surface as (False, reason)
    with the PID — not leave the monitor stuck and the UI hanging on
    'Stopping…' forever."""
    manager = JobManager()
    manager.start("005-x", tmp_path,
                  _python_command("import time; time.sleep(60)"))
    calls = []

    def denied(args, **kwargs):
        calls.append(kwargs)
        return subprocess.CompletedProcess(
            args=args, returncode=1, stdout="", stderr="拒绝访问")

    monkeypatch.setattr(subprocess, "run", denied)
    if sys.platform != "win32":
        monkeypatch.setattr(os, "killpg", lambda *args: None)
    ok, reason = manager.stop("005-x")
    assert ok is False
    assert "005" in reason or "PID" in reason or "manually" in reason
    if sys.platform == "win32":
        assert len(calls) == 2
        assert all(kw["creationflags"] & subprocess.CREATE_NO_WINDOW
                   and kw["errors"] == "replace" for kw in calls)
        assert "拒绝访问" in reason
    # real cleanup for the still-running stand-in
    monkeypatch.undo()
    manager.stop("005-x")
    deadline = time.time() + 10
    while manager.is_running("005-x") and time.time() < deadline:
        time.sleep(0.05)


def test_missing_inputs_checks_files_and_optional_kpoints(tmp_path):
    (tmp_path / "INCAR").write_text("# KSPACING = 0.25\n")
    (tmp_path / "POSCAR").write_text("structure")
    (tmp_path / "POTCAR").touch()
    assert missing_inputs(tmp_path) == ["KPOINTS", "POTCAR"]
    (tmp_path / "POTCAR").write_text("potential")
    (tmp_path / "INCAR").write_text("kspacing = 0.25\n")
    assert not missing_inputs(tmp_path)
    (tmp_path / "KPOINTS").mkdir()
    assert missing_inputs(tmp_path) == ["KPOINTS"]


def test_missing_inputs_checks_all_neb_frames(tmp_path):
    (tmp_path / "INCAR").write_text("IMAGES = 2 (intermediate images)\n")
    for name in ("KPOINTS", "POTCAR", "00/POSCAR", "02/POSCAR"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text("input")
    assert missing_inputs(tmp_path) == ["01/POSCAR", "03/POSCAR"]


def _runnable(project):
    run_id = project.add_run("test", "scf", {}, "s", "sha256:x", "gui")["id"]
    for name in ("INCAR", "KPOINTS", "POSCAR", "POTCAR"):
        (project.run_dir(run_id) / name).write_text("input")
    return run_id


@pytest.mark.parametrize("previous_log", [False, True])
def test_failed_launch_restores_status_and_old_log(tmp_path, previous_log):
    project = Project.create(tmp_path / "proj", "Test")
    run_id = _runnable(project)
    project.set_run_status(run_id, "done", source="executor")
    run_dir = project.run_dir(run_id)
    log = run_dir / STDOUT_NAME
    if previous_log:
        log.write_bytes(b"previous results")
    manager = JobManager()
    with pytest.raises(OSError):
        launch_run(project, run_id, manager, [str(tmp_path / "absent")],
                   6, _Ref(project))
    assert not manager.jobs()
    if previous_log:
        assert log.read_bytes() == b"previous results"
    else:
        assert not log.exists()
    assert not list(run_dir.glob("*.tmp"))
    assert Project.load(project.root).run_entry(run_id)["status"] == "done"
    assert json.loads((run_dir / "run.json").read_text())["status"] == "done"


def test_launch_rechecks_inputs_and_refuses_orphan_running_label(tmp_path):
    project = Project.create(tmp_path / "proj", "Test")
    run_id = _runnable(project)
    (project.run_dir(run_id) / "POTCAR").unlink()
    args = (project, run_id, JobManager(), ["unused"], 1, _Ref(project))
    with pytest.raises(FileNotFoundError, match="POTCAR"):
        launch_run(*args)
    assert project.run_entry(run_id)["status"] == "inputs-ready"
    project.set_run_status(run_id, "running", source="executor")
    with pytest.raises(RuntimeError, match="already"):
        launch_run(*args)
    assert not (project.run_dir(run_id) / STDOUT_NAME).exists()


def test_manifest_error_does_not_leave_phantom_running_status(tmp_path, monkeypatch):
    project = Project.create(tmp_path / "proj", "Test")
    run_id = _runnable(project)
    before = dict(project.run_entry(run_id))

    def denied():
        raise PermissionError("read-only manifest")

    monkeypatch.setattr(project, "_write_manifest", denied)
    with pytest.raises(PermissionError):
        launch_run(project, run_id, JobManager(), ["unused"], 1, _Ref(project))
    assert project.run_entry(run_id) == before
    assert not (project.run_dir(run_id) / STDOUT_NAME).exists()


@pytest.mark.parametrize("card", [b"[]", b'{"parameters": 1}', b"\xff"])
def test_bad_metadata_does_not_break_launch_or_exit_status(tmp_path, card):
    project = Project.create(tmp_path / "proj", "Test")
    run_id = _runnable(project)
    (project.run_dir(run_id) / "run.json").write_bytes(card)
    assert project.run_parameters(run_id) == {}
    project.set_run_status(run_id, "running", source="executor")
    finish_job(run_id, 0, _Ref(project), project)
    assert Project.load(project.root).run_entry(run_id)["status"] == "done"


def test_concurrent_exits_keep_both_statuses_after_close(tmp_path):
    project = Project.create(tmp_path / "proj", "Test")
    run_ids = [_runnable(project), _runnable(project)]
    for run_id in run_ids:
        project.set_run_status(run_id, "running", source="executor")
    gate = threading.Barrier(2)

    def finish(index):
        gate.wait(timeout=5)
        finish_job(run_ids[index], index, _Ref(None), project)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(finish, (0, 1)))
    assert [r["status"] for r in Project.load(project.root).runs] == ["done", "failed"]


@pytest.mark.parametrize("view", ["closed", "reopened", "switched"])
def test_exit_targets_original_folder_and_preserves_edits(tmp_path, view):
    project = Project.create(tmp_path / "a", "Original")
    other = Project.create(tmp_path / "b", "Other")
    run_id = _runnable(project)
    assert _runnable(other) == run_id
    ref = _Ref(project)
    finished = threading.Event()
    events = []

    class Manager(JobManager):
        def _on_job_started(self, info):
            events.append(info)
            # Reopen and edit the original, then possibly switch away.
            reopened = Project.load(project.root)
            _runnable(reopened)
            ref._project = {"closed": None, "reopened": reopened,
                            "switched": other}[view]

        def _on_job_finished(self, info, rc):
            events.append((info, rc, self.jobs()))
            finished.set()

    manager = Manager()
    started = launch_run(project, run_id, manager, _python_command("pass"), 1, ref)
    assert finished.wait(10)
    assert events[0] == started
    final, rc, jobs = events[1]
    assert final["pid"] == started["pid"] and final["elapsed_s"] >= 0
    assert not final["stopped"] and "write_error" not in final
    assert rc == 0 and jobs == []
    assert project.run_entry(run_id)["status"] == "done"
    if view == "reopened":
        assert ref.get().run_entry(run_id)["status"] == "done"
    latest = Project.load(project.root)
    assert [run["status"] for run in latest.runs] == ["done", "inputs-ready"]
    assert Project.load(other.root).run_entry(run_id)["status"] == "inputs-ready"


def test_serial_job_reports_one_rank_and_surfaces_write_error(tmp_path, monkeypatch):
    project = Project.create(tmp_path / "proj", "Test")
    run_id = _runnable(project)
    finished = threading.Event()
    final = {}

    class Manager(JobManager):
        def _on_job_started(self, info):
            # Simulate a manifest disappearing while VASP runs.
            (project.root / "project.json").unlink()

        def _on_job_finished(self, info, rc):
            final.update(info)
            finished.set()

    # A real subprocess, with a deterministic replacement for the
    # one-component serial VASP command.
    popen = subprocess.Popen
    monkeypatch.setattr(subprocess, "Popen", lambda args, **kw:
                        popen(_python_command("pass"), **kw))
    info = launch_run(project, run_id, Manager(), ["serial"], 8, _Ref(project))
    assert info["nproc"] == 1
    assert finished.wait(10)
    assert "project.json" in final["write_error"]


def test_stale_stop_cannot_target_replacement_pid(tmp_path):
    finished = threading.Event()
    final = {}

    class Manager(JobManager):
        def _on_job_finished(self, info, rc):
            final.update(info)
            finished.set()

    manager = Manager()
    info = manager.start("test", tmp_path, _python_command("import time; time.sleep(60)"))
    try:
        ok, reason = manager.stop("test", pid=info["pid"] + 1)
        assert not ok and "PID" in reason
        assert manager.is_running("test")
    finally:
        assert manager.stop("test", pid=info["pid"]) == (True, None)
    assert finished.wait(10)
    assert final["stopped"]
