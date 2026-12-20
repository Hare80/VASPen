"""Writing prepared VASP inputs without damaging previous files on failure."""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vaspen.core.project import Project


def active_run_for(path: Path, project: Project | None, jobs: Iterable[dict] = ()) -> str:
    """Check both open-project labels and live jobs from other projects."""
    target = path.resolve()
    for job in jobs:
        if target.is_relative_to(Path(job["run_dir"]).resolve()):
            return job["run_id"]
    if project is not None:
        for entry in project.runs:
            if (entry["status"] == "running" and
                    target.is_relative_to(project.run_dir(entry["id"]).resolve())):
                return entry["id"]
    return ""


def write_inputs(folder: Path, files: dict[str, str]) -> None:
    """Stage all inputs before replacing any file, including NEB frame files.

    The caller has already confirmed any overwrites. Unrelated files in
    an export folder must survive both success and failure.
    """
    folder = folder.resolve()
    paths = [Path(name) for name in files]
    for rel in paths:
        if (not rel.name or rel.anchor or ".." in rel.parts
                or not (folder / rel).parent.resolve().is_relative_to(folder)):
            raise ValueError(f"Invalid input file path: {rel}")
        if (folder / rel).is_symlink():
            raise ValueError(f"Refusing to overwrite a symbolic link: {rel}")
    folder.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix=".vaspen-", dir=folder))
    replaced: list[Path] = []
    keep_backup = False
    try:
        for rel, content in zip(paths, files.values()):
            staged = scratch / "new" / rel
            staged.parent.mkdir(parents=True, exist_ok=True)
            staged.write_text(content, encoding="utf-8", newline="\n")
        for rel in paths:
            target = folder / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                backup = scratch / "old" / rel
                backup.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(target, backup)
            os.replace(scratch / "new" / rel, target)
            replaced.append(rel)
    except OSError:
        for rel in reversed(replaced):
            backup = scratch / "old" / rel
            try:
                if backup.exists():
                    os.replace(backup, folder / rel)
                else:
                    (folder / rel).unlink(missing_ok=True)
            except OSError:
                keep_backup = True
        if keep_backup:
            raise OSError(f"Could not restore all inputs. Backups: {scratch / 'old'}")
        raise
    finally:
        if not keep_backup:
            shutil.rmtree(scratch, ignore_errors=True)
