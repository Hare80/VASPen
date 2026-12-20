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
import signal
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from vaspen.core.project import Project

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
_NO_WINDOW = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0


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
    bin_dir = Path(vasp_home).resolve() / "bin"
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


def missing_inputs(run_dir: str | Path) -> list[str]:
    """Missing or empty input files, relative to the calculation folder.

    Only INCAR *inputs* are consulted for optional KPOINTS and the
    number of NEB frames. No VASP output is interpreted.
    """
    from vaspen.core.neb import MAX_IMAGES
    from vaspen.core.vasp_input import parse_incar_content

    root = Path(run_dir)

    def present(name: str) -> bool:
        path = root / name
        try:
            return path.is_file() and path.stat().st_size > 0
        except OSError:
            return False

    tags = {}
    missing = []
    if present("INCAR"):
        try:
            text = (root / "INCAR").read_text("utf-8", errors="replace")
            parsed, _ = parse_incar_content(text)
            tags = {key.upper(): value for key, value in parsed.items()}
        except OSError:
            missing.append("INCAR")
    else:
        missing.append("INCAR")
    # VASPen's automatic mesh writes KPOINTS. Hand-edited runs may
    # instead supply KSPACING in INCAR and omit KPOINTS entirely.
    if not present("KPOINTS") and (
            not tags.get("KSPACING") or (root / "KPOINTS").exists()):
        missing.append("KPOINTS")
    if not present("POTCAR"):
        missing.append("POTCAR")
    try:
        images = int(tags.get("IMAGES", "0").split()[0])
    except (IndexError, ValueError):
        images = 0
    if 1 <= images <= MAX_IMAGES:
        for index in range(images + 2):
            name = f"{index:02d}/POSCAR"
            if not present(name):
                missing.append(name)
    elif not present("POSCAR") and not present("00/POSCAR"):
        missing.append("POSCAR")
    return missing


def _spawn(run_dir: Path, command: list[str]) -> subprocess.Popen:
    """Inherit a fresh stdout file, restoring the old one on launch error."""
    path = run_dir / STDOUT_NAME
    backup = None
    if path.is_file():
        backup = path.with_name(f".{STDOUT_NAME}.{uuid.uuid4().hex}.tmp")
        path.rename(backup)
    created = False
    try:
        with path.open("xb") as output:
            created = True
            # A calculation (including its MPI children) does not need
            # access to credentials for the interactive structure search.
            env = {**os.environ, **_RANK_ENV_PINS}
            for key in ("MP_API_KEY", "PMG_MAPI_KEY"):
                env.pop(key, None)
            proc = subprocess.Popen(
                command, cwd=str(run_dir), stdout=output, stderr=subprocess.STDOUT,
                env=env, creationflags=_NO_WINDOW,
                start_new_session=sys.platform != "win32")
    except Exception:
        if backup is not None:
            backup.replace(path)
        elif created:
            path.unlink(missing_ok=True)
        raise
    if backup is not None:
        try:
            backup.unlink()
        except OSError:
            logger.warning("Could not remove previous output %s", backup)
    return proc


@dataclass
class Job:
    """One live local VASP process."""

    run_id: str
    run_dir: str
    command: list[str]
    pid: int
    nproc: int
    popen: subprocess.Popen
    started: float = field(default_factory=time.monotonic)
    stop_requested: bool = False

    def describe(self) -> dict:
        return {
            "run_id": self.run_id,
            "run_dir": self.run_dir,
            "pid": self.pid,
            "nproc": self.nproc,
            "command": list(self.command),
            "elapsed_s": round(time.monotonic() - self.started, 1),
        }


class JobManager:
    """Tracks live local jobs (one instance per process).

    ``start`` spawns detached and returns immediately — callers never
    block on the calculation. A monitor thread waits for exit and
    invokes ``on_exit(run_id, returncode)`` before removing the job.
    GUI subclasses override the start/finish hooks to relay snapshots
    to the main thread.
    """

    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = threading.RLock()

    # -- queries --------------------------------------------------------

    def is_running(self, run_id: str, *, run_dir: str | Path | None = None) -> bool:
        """Check a global launcher slot or a specific project's run."""
        with self._lock:
            job = self._jobs.get(run_id)
            if job is None:
                return False
            return run_dir is None or Path(job.run_dir).resolve() == Path(run_dir).resolve()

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
            command = [str(part) for part in command]
            popen = _spawn(Path(run_dir), command)
            job = Job(run_id=run_id, run_dir=str(run_dir),
                      command=command, pid=popen.pid, nproc=nproc, popen=popen)
            self._jobs[run_id] = job
            info = job.describe()
        try:
            self._on_job_started(info)
        except Exception:
            logger.exception("_on_job_started hook failed for %s", run_id)

        def _monitor() -> None:
            try:
                returncode = popen.wait()
            except Exception as exc:  # pragma: no cover - OS-level oddity
                logger.error("job monitor failed for %s: %s", run_id, exc)
                returncode = -1
            final = job.describe()
            logger.info("local job %s exited with %s", run_id, returncode)
            # Keep the slot reserved through write-back: a fast rerun
            # must never receive the previous process's exit status.
            with self._lock:
                final["stopped"] = job.stop_requested and returncode != 0
                if on_exit is not None:
                    try:
                        on_exit(run_id, returncode)
                    except Exception as exc:
                        final["write_error"] = str(exc) or type(exc).__name__
                        logger.exception("on_exit callback failed for %s", run_id)
                self._jobs.pop(run_id, None)
            try:
                self._on_job_finished(final, returncode)
            except Exception:
                logger.exception("_on_job_finished hook failed for %s",
                                 run_id)

        threading.Thread(target=_monitor, daemon=True,
                         name=f"vaspen-job-{run_id}").start()
        return info

    def stop(self, run_id: str, *,
             pid: int | None = None) -> tuple[bool, str | None]:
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
            if pid is not None and pid != job.pid:
                return False, f"PID {pid} is no longer running for {run_id!r}"
            if not self._alive(job):
                return True, None
            job.stop_requested = True
        try:
            stopped, reason = self._terminate(job)
        except (OSError, subprocess.SubprocessError) as exc:
            stopped, reason = False, f"PID {job.pid}: {exc}"
        if not stopped:
            with self._lock:
                job.stop_requested = False
        return stopped, reason

    def _terminate(self, job: Job) -> tuple[bool, str | None]:
        if sys.platform == "win32":
            for args in (["taskkill", "/F", "/T", "/PID", str(job.pid)],
                         ["taskkill", "/F", "/PID", str(job.pid)]):
                if not self._alive(job):
                    return True, None
                proc = subprocess.run(args, capture_output=True,
                                      text=True, errors="replace", timeout=10,
                                      creationflags=_NO_WINDOW)
                if self._drained(job, 3.0):
                    return True, None
                logger.warning(
                    "stop(%s): %s rc=%s out=%r err=%r — escalating",
                    job.run_id, args[1], proc.returncode,
                    (proc.stdout or "")[:200], (proc.stderr or "")[:200])
            alive = self._alive(job)
            if alive is False:
                return True, None  # died between checks
            return False, (
                f"taskkill did not end PID {job.pid} "
                f"(rc={proc.returncode}: {(proc.stderr or proc.stdout or '').strip()[:120]}) "
                "— kill it manually (Task Manager)")
        # Each POSIX job starts in its own session; only signal that
        # process group so local MPI workers also receive the request.
        try:
            os.killpg(job.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        if self._drained(job, 5.0):
            return True, None
        return False, f"PID {job.pid} survived SIGTERM — kill it manually"

    def _alive(self, job: Job) -> bool:
        return job.popen.poll() is None

    def _drained(self, job: "Job", seconds: float) -> bool:
        """True once the process handle reports exit within the
        budget (coarse 0.1 s poll)."""
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if self._alive(job) is False:
                return True
            time.sleep(0.1)
        return self._alive(job) is False

    # -- hook (GUI override point) ---------------------------------------

    def _on_job_started(self, info: dict) -> None:
        """Called before starting the exit monitor, including fast exits."""

    def _on_job_finished(self, info: dict, returncode: int) -> None:
        """Called from the monitor thread after on_exit. Default no-op."""


def launch_run(project: Project, run_id: str, manager: JobManager,
               command: list[str], nproc: int, project_ref) -> dict:
    """Validate and start a project run through the shared GUI/MCP path."""
    with manager._lock:
        entry = project.run_entry(run_id)
        if manager.is_running(run_id):
            raise RuntimeError(f"Run {run_id} already has a running local job.")
        previous = entry["status"]
        if previous == "running":
            raise RuntimeError(
                f"Run {run_id} is already marked running. Verify the process "
                "has ended before resetting its status.")
        run_dir = project.run_dir(run_id)
        missing = missing_inputs(run_dir)
        if missing:
            raise FileNotFoundError(
                f"Run {run_id} is missing inputs: {', '.join(missing)}.")
        project.set_run_status(run_id, "running", source="executor")
        try:
            return manager.start(
                run_id, run_dir, command, nproc=1 if len(command) == 1 else nproc,
                on_exit=lambda rid, rc: finish_job(rid, rc, project_ref, project))
        except Exception:
            project.set_run_status(run_id, previous, source="executor")
            raise


def finish_job(run_id: str, returncode: int, project_ref,
               launched: Project | None = None) -> None:
    """Write the exit to the launch folder, mirroring a reopened view."""
    try:
        current = project_ref.get()
    except Exception:
        current = None
    status = "done" if returncode == 0 else "failed"
    if launched is not None:
        launched.finish_local_run(run_id, status, current)
        return
    # Legacy callers without a captured project have no durable target.
    if current is not None:
        try:
            current.set_run_status(run_id, status, source="executor")
        except ValueError:
            pass  # vanished run
