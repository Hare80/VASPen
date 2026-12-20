"""Calculation projects — folder-as-project with a JSON manifest.

A project is an ORDINARY directory (git-friendly, AI-navigable, no
binary database — settled §7.15)::

    my-project/
    ├── project.json          # the manifest (schema-versioned)
    ├── structures/           # source structures ("materials")
    └── runs/                 # one directory per calculation (standard
        │                     # VASP layout inside, outputs land there)
        ├── 001-scf-fe3o4/
        │   ├── run.json      # per-run provenance card
        │   └── INCAR KPOINTS POSCAR POTCAR
        └── 002-neb-o-diff/

Design boundaries (settled):

- VASP output files are NEVER parsed here — run status is a label set
  by the user or the AI (whitelisted values); at most a caller may
  display file-existence hints.
- Plain-English ValueError messages (transform.py precedent — no _tr
  contexts; this module is AI-facing as much as GUI-facing).
- The manifest is written atomically (temp file + os.replace) after
  every mutation — projects autosave; there is no "save project" step.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
import threading
import time
from pathlib import Path

from vaspen import __version__
from vaspen.core.input_files import write_inputs
from vaspen.core.project_json import validate_entries, write_json

SCHEMA_VERSION = 1

#: Whitelisted run statuses (draft = directory exists but no inputs —
#: create_run always writes inputs, so runs start at inputs-ready).
RUN_STATUSES = ("inputs-ready", "submitted", "running", "done", "failed")

MANIFEST_NAME = "project.json"
STRUCTURES_DIR = "structures"
RUNS_DIR = "runs"


def slugify(text: str) -> str:
    """Windows-safe lowercase slug: [a-z0-9-], collapsed separators."""
    # Keep letters from all scripts. Chinese task names must not all
    # turn into the same generic "item" after the numeric prefix.
    slug = re.sub(r"[\W_]+", "-", text.lower()).strip("-")
    return slug or "item"


def sha256_file(path: str | Path) -> str:
    """`sha256:<hex>` digest of a file's bytes."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


class Project:
    """One on-disk project directory bound to its manifest."""

    # The GUI and job monitor threads may hold different Project
    # instances for the same folder after a close/reopen.
    _manifest_lock = threading.RLock()

    def __init__(self, root: Path, manifest: dict) -> None:
        self._root = root
        self._manifest = manifest

    # -- lifecycle ------------------------------------------------------

    @classmethod
    def create(cls, directory: str | Path, name: str) -> "Project":
        """Create the project skeleton in ``directory`` (must not
        already contain a manifest)."""
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        if (root / MANIFEST_NAME).exists():
            raise ValueError(
                f"{root / MANIFEST_NAME} already exists — open the "
                "project instead of creating it.")
        (root / STRUCTURES_DIR).mkdir()
        (root / RUNS_DIR).mkdir()
        manifest = {
            "schema": SCHEMA_VERSION,
            "name": name,
            "created": _now(),
            "structures": [],
            "runs": [],
        }
        project = cls(root, manifest)
        project._write_manifest()
        return project

    @classmethod
    def load(cls, directory: str | Path) -> "Project":
        """Load an existing project (manifest required)."""
        root = Path(directory)
        manifest_path = root / MANIFEST_NAME
        if not manifest_path.exists():
            raise ValueError(
                f"No {MANIFEST_NAME} in {root} — not a VASPen project.")
        try:
            manifest = json.loads(manifest_path.read_text("utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"Cannot read {manifest_path}: {exc}") from exc
        if not isinstance(manifest, dict) or "schema" not in manifest:
            raise ValueError(
                f"{manifest_path} is not a valid project manifest.")
        if type(manifest["schema"]) is not int or manifest["schema"] != SCHEMA_VERSION:
            raise ValueError(
                f"Project schema {manifest['schema']} is newer/different "
                f"than supported {SCHEMA_VERSION}.")
        validate_entries(manifest, RUN_STATUSES)
        # Dirs may be missing in a hand-trimmed project — recreate.
        for sub in (STRUCTURES_DIR, RUNS_DIR):
            (root / sub).mkdir(exist_ok=True)
        return cls(root, manifest)

    # -- queries --------------------------------------------------------

    @property
    def root(self) -> Path:
        return self._root

    @property
    def name(self) -> str:
        return str(self._manifest.get("name", self._root.name))

    @property
    def manifest(self) -> dict:
        return self._manifest

    @property
    def structures(self) -> list[dict]:
        return list(self._manifest["structures"])

    @property
    def runs(self) -> list[dict]:
        return list(self._manifest["runs"])

    def structure_path(self, structure_id: str) -> Path:
        for entry in self._manifest["structures"]:
            if entry["id"] == structure_id:
                path = self._root / entry["file"]
                if not path.exists():
                    raise ValueError(
                        f"Structure file missing: {path}")
                return path
        raise ValueError(f"Unknown structure id: {structure_id}")

    def run_dir(self, run_id: str) -> Path:
        for entry in self._manifest["runs"]:
            if entry["id"] == run_id:
                return self._root / RUNS_DIR / entry["dir"]
        raise ValueError(f"Unknown run id: {run_id}")

    def run_files(self, run_id: str) -> list[Path]:
        """All files in the run directory, as paths RELATIVE to it
        (recursive — NEB image subdirectories included), sorted. Names
        only: nothing is ever parsed here (§7.15)."""
        run_dir = self.run_dir(run_id)
        files: list[Path] = []
        for path in sorted(run_dir.rglob("*")):
            if path.is_file():
                files.append(path.relative_to(run_dir))
        return files

    def run_entry(self, run_id: str) -> dict:
        for entry in self._manifest["runs"]:
            if entry["id"] == run_id:
                return entry
        raise ValueError(f"Unknown run id: {run_id}")

    def next_run_number(self) -> int:
        """One past the highest existing run number (never recycled)."""
        highest = 0
        for entry in self._manifest["runs"]:
            match = re.match(r"^(\d+)-", entry["id"])
            if match:
                highest = max(highest, int(match.group(1)))
        return highest + 1

    # -- mutations (each autosaves the manifest) ------------------------

    def add_structure(self, src_path: str | Path, name: str | None = None,
                      metadata: dict | None = None) -> dict:
        """Copy a structure file into structures/ and register it.

        IDs are slugs of the stem; a collision appends -2, -3, … (the
        FILE is still copied — same name, different content, is a
        distinct material)."""
        src = Path(src_path)
        if not src.exists():
            raise ValueError(f"File not found: {src}")
        if metadata and {"id", "file", "digest", "added"}.intersection(metadata):
            raise ValueError("Structure metadata cannot replace identity fields.")
        stem = name or src.stem
        base = slugify(stem)
        existing = {entry["id"] for entry in self._manifest["structures"]}
        struct_id = base
        counter = 2
        while struct_id in existing:
            struct_id = f"{base}-{counter}"
            counter += 1
        dest = self._root / STRUCTURES_DIR / src.name
        # Both NEB endpoints are usually named POSCAR. A renamed copy
        # needs a recognizable extension to open again from the project.
        suffix = ".vasp" if src.name.upper() in ("POSCAR", "CONTCAR") else src.suffix
        serial = 1
        while dest.exists() or dest.is_symlink():
            stem = struct_id if serial == 1 else f"{struct_id}-{serial}"
            dest = self._root / STRUCTURES_DIR / f"{stem}{suffix}"
            serial += 1
        output = dest.open("xb")
        try:
            with output, src.open("rb") as source:
                shutil.copyfileobj(source, output)
            entry = {
                "id": struct_id,
                "file": dest.relative_to(self._root).as_posix(),
                "digest": sha256_file(dest),
                "added": _now(),
                **(metadata or {}),
            }
            with self._manifest_lock:
                self._manifest["structures"].append(entry)
                try:
                    self._write_manifest()
                except (OSError, TypeError, ValueError):
                    self._manifest["structures"].remove(entry)
                    raise
        except (OSError, TypeError, ValueError):
            dest.unlink(missing_ok=True)
            raise
        return entry

    def register_structure_file(self, src_path: str | Path,
                                formula: str | None = None,
                                ) -> tuple[str, str]:
        """Match a structure file against the registered ones and
        register it only when genuinely new. Returns
        ``(structure_id, digest)``.

        Matching is by resolved path first, then by content digest
        (the caller may still point at the original file a structure
        was copied from — same bytes, same material). Run creation
        from the GUI and MCP both route through here so an already
        registered file never registers a duplicate."""
        src = Path(src_path).resolve()
        if not src.exists():
            raise ValueError(f"File not found: {src}")
        digest = sha256_file(src)
        for entry in self._manifest["structures"]:
            try:
                registered = self.structure_path(entry["id"]).resolve()
            except ValueError:
                continue  # registered file deleted — skip, don't crash
            if registered == src:
                if entry.get("digest") == digest:
                    return entry["id"], entry["digest"]
                # same path, CHANGED content — the registered entry
                # describes the old material; fall through and register
                # the new one (a stale digest must never be stamped onto
                # a run card)
                break
        for entry in self._manifest["structures"]:
            if entry.get("digest") == digest:
                return entry["id"], entry["digest"]
        metadata = {"formula": formula} if formula else None
        entry = self.add_structure(src, metadata=metadata)
        return entry["id"], entry["digest"]

    def next_run_id(self, name: str) -> str:
        """Preview the same id that add_run will allocate."""
        return f"{self.next_run_number():03d}-{slugify(name)}"

    def add_run(self, slug: str, rtype: str, params: dict,
                structure_id: str, structure_digest: str,
                via: str, *, inputs: dict[str, str] | None = None,
                materials_project_id: str = "") -> dict:
        """Publish the run card and any prepared inputs as one directory."""
        run_id = self.next_run_id(slug)
        run_dirname = run_id
        run_dir = self._root / RUNS_DIR / run_dirname
        if run_dir.exists():
            raise ValueError(f"Run directory already exists: {run_dir}")
        card = {
            "id": run_id,
            "type": rtype,
            "structure_id": structure_id,
            "structure_digest": structure_digest,
            "parameters": params,
            "generated_by": {
                "app": "VASPen",
                "version": __version__,
                "via": via,
            },
            "status": "inputs-ready",
            "created": _now(),
        }
        # Source provenance is independent of replaceable VASP parameters.
        if materials_project_id:
            from vaspen.core.materials_project import valid_id
            if not valid_id(materials_project_id):
                raise ValueError("Invalid material ID")
            card["materials_project_id"] = materials_project_id
        entry = {
            "id": run_id,
            "dir": run_dirname,
            "type": rtype,
            "structure": structure_id,
            "status": "inputs-ready",
            "created": card["created"],
        }
        # The panel must never see an inputs-ready run after a failed
        # export. Keep the staging directory on the same filesystem.
        run_dir.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=run_dir.parent, prefix=".new-") as tmp:
            staged = Path(tmp) / "run"
            staged.mkdir()
            if inputs:
                write_inputs(staged, inputs)
            write_json(staged / "run.json", card)
            with self._manifest_lock:
                staged.rename(run_dir)
                self._manifest["runs"].append(entry)
                try:
                    self._write_manifest()
                except (OSError, TypeError, ValueError):
                    self._manifest["runs"].remove(entry)
                    run_dir.rename(staged)
                    raise
        return {**entry, "card": card}

    def remove_run(self, run_id: str, force: bool = False) -> None:
        """Delete a run — manifest entry AND the whole runs/<id>/
        directory (inputs, frames and calculation outputs alike; not
        undoable). A run marked submitted/running is refused unless
        ``force``: deleting the directory of a job that may still be
        executing is almost always a mistake.

        Numbers are never reused while a higher-numbered run exists;
        deleting the highest-numbered run lets the next add_run take
        its number (same as hand-managed project folders)."""
        entry = self.run_entry(run_id)
        if entry["status"] in ("submitted", "running") and not force:
            raise ValueError(
                f"Run {run_id} is {entry['status']} — refusing to "
                "delete it. Pass force=True to delete anyway.")
        run_dir = self.run_dir(run_id)
        # disk first: a locked/partial delete leaves the run
        # registered (retryable) instead of a manifest entry pointing
        # at a vanished directory
        if run_dir.exists():
            shutil.rmtree(run_dir)
        self._manifest["runs"].remove(entry)
        self._write_manifest()

    def set_run_status(self, run_id: str, status: str,
                       *, source: str = "manual") -> dict:
        """Set a run's status label.

        Status ownership (§7.17): ``running`` is set ONLY by launching
        a calculation, and ``done`` claims a completed calculation —
        manual (``source="manual"``, the default: GUI menu, run
        editor, MCP set_run_status) writes are refused for ``running``
        and for ``done`` without calculation outputs on disk. The
        executor paths (``source="executor"``: submit_run, the local
        launcher, finish_job) bypass these rules. ``failed``,
        ``submitted`` and ``inputs-ready`` are always settable by hand
        (failed covers crashed manual runs and stuck labels;
        inputs-ready is the rerun reset).
        """
        if status not in RUN_STATUSES:
            raise ValueError(
                f"Status must be one of {', '.join(RUN_STATUSES)} "
                f"(got {status!r}).")
        entry = self.run_entry(run_id)
        if source != "executor":
            if status == "running":
                raise ValueError(
                    "Status 'running' is set only by launching a "
                    "calculation (Run Locally / submit_run) — not by "
                    "hand.")
            if status == "done" and not self._has_outputs(run_id):
                raise ValueError(
                    "Status 'done' needs calculation outputs "
                    "(CONTCAR/OSZICAR) in the run directory — run the "
                    "calculation first, or use 'failed'.")
        with self._manifest_lock:
            previous = dict(entry)
            entry["status"] = status
            entry["status_changed"] = _now()
            try:
                self._write_manifest()
            except OSError:
                entry.clear()
                entry.update(previous)
                raise
        # keep the provenance card in sync
        card_path = self.run_dir(run_id) / "run.json"
        if card_path.exists():
            try:
                card = json.loads(card_path.read_text("utf-8"))
                if isinstance(card, dict):
                    card["status"] = status
                    write_json(card_path, card)
            except (OSError, ValueError):
                pass  # panel metadata is authoritative; card is best-effort
        return dict(entry)

    def finish_local_run(self, run_id: str, status: str,
                         current: Project | None) -> None:
        """Commit an exit to its original folder, even after a switch.

        The folder may have been reopened, edited and closed again.
        Merge just the exit into the latest manifest, then mirror it to
        in-memory views without saving a potentially stale project.
        """
        with self._manifest_lock:
            latest = Project.load(self._root)
            entry = latest.run_entry(run_id)
            if (entry.get("status") != "running"
                    or entry.get("created") != self.run_entry(run_id).get("created")):
                raise ValueError(f"Run {run_id} was replaced or reset during execution.")
            updated = latest.set_run_status(run_id, status, source="executor")
            self.run_entry(run_id).update(updated)
            if (current is not None and current is not self
                    and current.root.resolve() == self.root.resolve()):
                current.run_entry(run_id).update(updated)

    def _has_outputs(self, run_id: str) -> bool:
        """CONTCAR/OSZICAR anywhere in the run dir (NEB frames
        included) — file EXISTENCE only, contents are never parsed."""
        return any(f.name in ("CONTCAR", "OSZICAR")
                   for f in self.run_files(run_id))

    def run_parameters(self, run_id: str) -> dict:
        """The run's parameter dict from its provenance card."""
        card_path = self.run_dir(run_id) / "run.json"
        if not card_path.exists():
            return {}
        try:
            card = json.loads(card_path.read_text("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return {}
        params = card.get("parameters") if isinstance(card, dict) else None
        return params if isinstance(params, dict) else {}

    def update_run_parameters(self, run_id: str, parameters: dict,
                              replace: bool = False) -> dict:
        """Set the run's provenance-card parameters. Merges by default;
        ``replace=True`` swaps the whole parameter dict (input
        regeneration uses replace so stale overrides never survive).
        Manifest runs entries carry no parameters — the card is the
        single source."""
        if not isinstance(parameters, dict):
            raise ValueError("parameters must be a dict.")
        self.run_entry(run_id)  # validate the id
        card_path = self.run_dir(run_id) / "run.json"
        try:
            card = json.loads(card_path.read_text("utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"Cannot read run card: {exc}") from exc
        if not isinstance(card, dict) or not isinstance(card.get("parameters", {}), dict):
            raise ValueError("Invalid run card parameters")
        merged = parameters if replace else {
            **card.get("parameters", {}), **parameters}
        card["parameters"] = merged
        card["parameters_updated"] = _now()
        write_json(card_path, card)
        return dict(merged)

    def add_edition(self, run_id: str, via: str) -> None:
        """Append an edit-history entry to the run's provenance card
        (the run editor writes files directly; the card records WHAT
        happened, not a reverse-engineered parameter dict)."""
        self.run_entry(run_id)  # validate
        card_path = self.run_dir(run_id) / "run.json"
        try:
            card = json.loads(card_path.read_text("utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(card, dict) or not isinstance(card.get("edits", []), list):
            return
        card.setdefault("edits", []).append({"via": via,
                                             "time": _now()})
        write_json(card_path, card)

    def write_run_inputs(self, run_id: str, model, preset: str = "scf",
                         incar_overrides: dict | None = None,
                         kpoints_mode: str = "automatic",
                         kpoints_params: dict | None = None,
                         potcar_library: str = "",
                         functional: str = "PBE",
                         poscar_direct: bool = False,
                         run_type: str = "",
                         potcar_variants: dict | None = None) -> dict:
        """(Re)generate the VASP input files in the run directory from
        ``model`` and record the parameters on the provenance card.

        NEB runs (``run_type == "neb"``) only get INCAR/KPOINTS/POTCAR:
        no root POSCAR, frame directories are never touched, and an
        existing IMAGES value in the run's INCAR is preserved (the
        frame count on disk is authoritative). ``potcar_variants``
        pins the pseudopotential per element (regenerations parse it
        from the run's existing POTCAR — a regenerate must not
        silently swap Fe_pv → Fe or drop an *_h pseudo-hydrogen)."""
        from vaspen.core.vasp_input import (
            INCAR_PRESETS,
            format_incar_content,
            generate_all_inputs,
            generate_kpoints_automatic,
            generate_potcar,
        )

        run_dir = self.run_dir(run_id)
        if run_type == "neb":
            tags = dict(INCAR_PRESETS.get(preset, INCAR_PRESETS["neb"]))
            tags.pop("_description", None)
            # the frames on disk decide IMAGES — never the preset blank
            existing = run_dir / "INCAR"
            if existing.exists():
                for line in existing.read_text("utf-8").splitlines():
                    if line.strip().upper().startswith("IMAGES"):
                        tags["IMAGES"] = line.split("=", 1)[1].strip()
                        break
            if str(tags.get("IMAGES", "")).strip() == "":
                frames = sum(1 for child in run_dir.iterdir()
                             if child.is_dir() and child.name.isdigit())
                if frames > 2:
                    tags["IMAGES"] = str(frames - 2)
            tags.update(incar_overrides or {})
            kp = {k: v for k, v in (kpoints_params or {}).items()
                  if k in ("k_spacing", "gamma_centered")}
            contents = {
                "INCAR": format_incar_content(tags),
                "KPOINTS": generate_kpoints_automatic(model.cell, **kp),
                "POSCAR": "",  # NEB: frames are the structures
                "POTCAR": "",
            }
            if potcar_library:
                potcar_content, _paths = generate_potcar(
                    model.unique_symbols, potcar_library, functional,
                    variants=potcar_variants)
                contents["POTCAR"] = potcar_content
        else:
            contents = generate_all_inputs(
                model,
                incar_preset=preset,
                incar_overrides=incar_overrides,
                kpoints_mode=kpoints_mode,
                kpoints_params=kpoints_params,
                potcar_library=potcar_library,
                functional=functional,
                poscar_direct=poscar_direct,
                potcar_variants=potcar_variants,
            )
        files: dict[str, str] = {}
        for name, content in contents.items():
            if not content:
                continue
            target = run_dir / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            files[name] = str(target)
        # REPLACE: regeneration defines the full parameter set — stale
        # overrides from a previous generation must not survive.
        self.update_run_parameters(run_id, {
            "preset": preset,
            "kpoints_mode": kpoints_mode,
            "kpoints_params": kpoints_params or {},
            "functional": functional,
            "potcar_variants": potcar_variants or {},
            "poscar_direct": bool(poscar_direct),
            **(incar_overrides or {}),
        }, replace=True)
        return files

    # -- persistence ----------------------------------------------------

    def _write_manifest(self) -> None:
        """Atomic manifest write — a crash never leaves half a file."""
        with self._manifest_lock:
            write_json(self._root / MANIFEST_NAME, self._manifest)


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")
