"""Tests for the local VASP execution backend (§7.17).

No real VASP installation is ever referenced: command building is
checked against dummy FILES (existence only) and lifecycle tests
spawn ``sys.executable -c`` stand-ins.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import pytest

from vaspen.core.runner import (
    STDOUT_NAME,
    JobManager,
    build_command,
    finish_job,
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
    from ase.build import bulk

    from vaspen.core.project import Project

    project = Project.create(tmp_path / "proj", "T")
    project.add_run("r", "scf", {}, "s", "sha256:x", "gui")
    ref = _Ref(project)
    finish_job("001-r", 0, ref)
    assert project.run_entry("001-r")["status"] == "done"
    finish_job("001-r", 2, ref)
    assert project.run_entry("001-r")["status"] == "failed"


def test_finish_job_tolerates_deleted_run_and_no_project(tmp_path):
    from ase.build import bulk  # noqa: F401  (import parity with above)

    from vaspen.core.project import Project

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
    monkeypatch.setattr(
        "vaspen.core.runner.subprocess.run",
        lambda *a, **k: subprocess.CompletedProcess(
            args=a, returncode=1, stdout="", stderr="拒绝访问"))
    ok, reason = manager.stop("005-x")
    assert ok is False
    assert "005" in reason or "PID" in reason or "manually" in reason
    # real cleanup for the still-running stand-in
    monkeypatch.undo()
    manager.stop("005-x")
    deadline = time.time() + 10
    while manager.is_running("005-x") and time.time() < deadline:
        time.sleep(0.05)
