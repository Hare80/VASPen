"""Local VASP execution backend (§7.17).

Runs a project run's VASP calculation IN PLACE (the run directory is
the working directory — VASP reads INCAR/POSCAR/KPOINTS/POTCAR from
cwd) with the locally installed VASP + MPI. Status write-back is
exit-code only: 0 → done, anything else → failed. VASP OUTPUT CONTENT
IS NEVER PARSED (settled §7.15 rule) — the launcher watches a process,
not physics.

The MS-MPI launch shape (env pins against OpenBLAS/OpenMP core
oversubscription) is the standard local convention:

    mpiexec -n <N> -env OMP_NUM_THREADS 1 -env OPENBLAS_NUM_THREADS 1
            -env OMP_DYNAMIC FALSE -env OMP_MAX_ACTIVE_LEVELS 1
            <vasp_std|vasp_gam|vasp_ncl>

``vasp_home`` is never hardcoded — the user configures their
installation root in Preferences (AppConfig); no machine-specific
path lives in this repository.

A remote (SSH) backend slots in later behind the same JobManager
surface.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

#: Environment pins every rank must carry (single BLAS thread per
#: rank; multi-level OpenMP off) — duplicated into the child env even
#: when mpiexec -env already sets them (belt and braces, backend-agnostic).
_RANK_ENV_PINS = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_DYNAMIC": "FALSE",
    "OMP_MAX_ACTIVE_LEVELS": "1",
}

#: Allowed executable variants (standard / gamma-only / non-collinear).
EXECUTABLES = ("vasp_std", "vasp_gam", "vasp_ncl")

#: stdout of the launched process lands in the run directory under
#: this name (readable via the read-only text viewer / read_run_file).
STDOUT_NAME = "vasp.out"

_EXE_SUFFIX = ".exe" if sys.platform == "win32" else ""


def build_command(vasp_home: str | Path, executable: str = "vasp_std",
                  nproc: int = 4) -> list[str]:
    """Full launch command for a local VASP installation.

    ``vasp_home`` is the installation root containing ``bin/`` with
    the executables (and typically mpiexec). Uses the bundled mpiexec
    when present (MS-MPI ``-env`` pin style); falls back to running
    the bare executable serially when it is not.

    Raises FileNotFoundError when the executable does not exist — a
    wrong root must fail loudly, never launch something else.
    """
    if executable not in EXECUTABLES:
        raise ValueError(
            f"executable must be one of {', '.join(EXECUTABLES)} "
            f"(got {executable!r}).")
    nproc = int(nproc)
    if not 1 <= nproc <= 256:
        raise ValueError(f"nproc must be within 1..256 (got {nproc}).")
    bin_dir = Path(vasp_home) / "bin"
    exe = bin_dir / f"{executable}{_EXE_SUFFIX}"
    if not exe.is_file():
        raise FileNotFoundError(
            f"{executable} not found in {bin_dir} — set the VASP "
            "installation root in the VASPen Preferences "
            "(Local Execution).")

    mpiexec = bin_dir / f"mpiexec{_EXE_SUFFIX}"
    if mpiexec.is_file():
        command = [str(mpiexec), "-n", str(nproc)]
        for key, value in _RANK_ENV_PINS.items():
            command += ["-env", key, value]
        command.append(str(exe))
        return command
    # no bundled MPI — run the bare executable (serial)
    return [str(exe)]


@dataclass
class Job:
    """One live local VASP process."""

    run_id: str
    run_dir: str
    command: list[str]
    pid: int
    nproc: int
    started: float = field(default_factory=time.time)
    popen: object = None  # subprocess.Popen (excluded from describe)

    def describe(self) -> dict:
        return {
            "run_id": self.run_id,
            "run_dir": self.run_dir,
            "pid": self.pid,
            "nproc": self.nproc,
            "command": list(self.command),
            "elapsed_s": round(time.time() - self.started, 1),
        }


class JobManager:
    """Tracks live local jobs (one instance per process).

    ``start`` spawns detached and returns immediately — callers never
    block on the calculation. A monitor thread waits for exit and
    invokes ``on_exit(run_id, returncode)`` followed by the
    ``_on_job_finished`` hook (a no-op here; GUI subclasses override
    it to marshal a refresh onto the main thread).
    """

    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    # -- queries --------------------------------------------------------

    def is_running(self, run_id: str) -> bool:
        with self._lock:
            return run_id in self._jobs

    def jobs(self) -> list[dict]:
        with self._lock:
            return [job.describe() for job in self._jobs.values()]

    # -- lifecycle ------------------------------------------------------

    def start(self, run_id: str, run_dir: str | Path, command: list[str],
              nproc: int = 1, on_exit=None) -> dict:
        """Launch ``command`` in ``run_dir`` (stdout+stderr → vasp.out).

        Raises RuntimeError when this run already has a live job."""
        with self._lock:
            if run_id in self._jobs:
                raise RuntimeError(
                    f"Run {run_id} already has a running local job.")
        out_path = Path(run_dir) / STDOUT_NAME
        out_handle = open(out_path, "w", encoding="utf-8",
                          errors="replace", newline="\n")
        creationflags = (subprocess.CREATE_NO_WINDOW
                         if sys.platform == "win32" else 0)
        env = dict(os.environ)
        env.update(_RANK_ENV_PINS)
        try:
            popen = subprocess.Popen(
                [str(part) for part in command], cwd=str(run_dir),
                stdout=out_handle, stderr=subprocess.STDOUT,
                env=env, creationflags=creationflags)
        except Exception:
            out_handle.close()
            raise
        job = Job(run_id=run_id, run_dir=str(run_dir),
                  command=[str(p) for p in command],
                  pid=popen.pid, nproc=nproc, popen=popen)
        with self._lock:
            self._jobs[run_id] = job

        def _monitor() -> None:
            try:
                returncode = popen.wait()
            except Exception as exc:  # pragma: no cover - OS-level oddity
                logger.error("job monitor failed for %s: %s", run_id, exc)
                returncode = -1
            finally:
                out_handle.close()
            with self._lock:
                self._jobs.pop(run_id, None)
            logger.info("local job %s exited with %s", run_id, returncode)
            if on_exit is not None:
                try:
                    on_exit(run_id, returncode)
                except Exception:
                    logger.exception("on_exit callback failed for %s",
                                     run_id)
            try:
                self._on_job_finished(run_id, returncode)
            except Exception:
                logger.exception("_on_job_finished hook failed for %s",
                                 run_id)

        threading.Thread(target=_monitor, daemon=True,
                         name=f"vaspen-job-{run_id}").start()
        return job.describe()

    def stop(self, run_id: str) -> tuple[bool, str | None]:
        """Terminate a live job's process TREE and VERIFY it died.

        MS-MPI trees are deep (mpiexec → smpd → ranks) and a single
        taskkill /T can fail partially and SILENTLY — an unverified
        stop once left the launcher alive with the monitor stuck on
        wait() and the UI saying "Stopping…" forever. Now: kill, poll
        the Popen for up to 3 s, escalate once, poll again; returns
        (True, None) when the process is gone or (False, reason) —
        the caller surfaces the PID for a manual kill."""
        with self._lock:
            job = self._jobs.get(run_id)
        if job is None:
            return False, f"no live job for {run_id!r}"
        if sys.platform == "win32":
            for args in (["taskkill", "/F", "/T", "/PID", str(job.pid)],
                         ["taskkill", "/F", "/PID", str(job.pid)]):
                proc = subprocess.run(args, capture_output=True,
                                      text=True)
                if self._drained(job, 3.0):
                    return True, None
                logger.warning(
                    "stop(%s): %s rc=%s out=%r err=%r — escalating",
                    run_id, args[1], proc.returncode,
                    (proc.stdout or "")[:200], (proc.stderr or "")[:200])
            alive = self._alive(job)
            if alive is False:
                return True, None  # died between checks
            return False, (
                f"taskkill did not end PID {job.pid} "
                f"(rc={proc.returncode}: {(proc.stderr or proc.stdout or '').strip()[:120]}) "
                "— kill it manually (Task Manager)")
        try:
            os.kill(job.pid, 15)
        except OSError:
            pass
        if self._drained(job, 5.0):
            return True, None
        return False, f"PID {job.pid} survived SIGTERM — kill it manually"

    def _alive(self, job: "Job") -> bool | None:
        """True/False from Popen.poll(); None when the answer is
        unavailable (Popen handle lost)."""
        popen = getattr(job, "popen", None)
        if popen is None:
            return None
        return popen.poll() is None

    def _drained(self, job: "Job", seconds: float) -> bool:
        """True once the process handle reports exit within the
        budget (coarse 0.1 s poll)."""
        deadline = time.time() + seconds
        while time.time() < deadline:
            if self._alive(job) is False:
                return True
            time.sleep(0.1)
        return self._alive(job) is False

    # -- hook (GUI override point) ---------------------------------------

    def _on_job_finished(self, run_id: str, returncode: int) -> None:
        """Called from the monitor thread after on_exit. Default no-op."""


def finish_job(run_id: str, returncode: int, project_ref) -> None:
    """Shared on_exit callback: exit code → status label.

    Resolves the project AT COMPLETION TIME (it may have been closed
    and reopened meanwhile) and tolerates a vanished run — a deleted
    run's late completion must not crash the monitor thread.
    """
    try:
        project = project_ref.get()
    except Exception:
        project = None
    if project is None:
        return
    try:
        project.set_run_status(
            run_id, "done" if returncode == 0 else "failed",
            source="executor")
    except ValueError:
        pass  # run deleted while its job was still running
