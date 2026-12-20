"""Curated, offline teaching structures. Never enumerate the user's folders."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path, PurePosixPath
import re
import sys

SECTIONS = ("01-basics", "02-bulk", "03-surfaces", "04-molecules",
            "05-advanced", "06-neb")


def examples_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent / "examples"
    if "__compiled__" in globals():
        return Path(sys.argv[0]).resolve().parent / "examples"
    return Path(__file__).resolve().parents[2] / "examples"


def _valid_path(raw: str) -> bool:
    if not isinstance(raw, str) or not re.fullmatch(r"[A-Za-z0-9_./-]+", raw):
        return False
    path = PurePosixPath(raw)
    parts = path.parts
    if not parts or parts[0] not in SECTIONS or raw != path.as_posix() or ".." in parts:
        return False
    if parts[0] == "06-neb":
        return len(parts) == 4 and parts[2] in ("initial", "final") and parts[3] == "POSCAR"
    return (len(parts) == 2 and path.suffix in (".vasp", ".cif", ".xyz")
            and not path.name.lower().startswith(("mp-", "potcar", "potpaw")))


@dataclass(frozen=True)
class Example:
    path: str
    name_zh: str
    name_en: str
    guide_zh: str
    guide_en: str
    formula: str
    sites: int
    final: str = ""
    bulk: str = ""

    @property
    def section(self) -> str:
        return self.path.split("/", 1)[0]

    def file(self, root: Path, *, final=False) -> Path:
        """Only regular files inside the curated tree may be opened."""
        relative = self.final if final else self.path
        if not _valid_path(relative):
            raise ValueError("Invalid example path")
        root = root.resolve()
        path = root / relative
        if (not path.is_file() or not path.resolve().is_relative_to(root)
                or path.is_symlink()):
            raise FileNotFoundError("Example unavailable")
        return path


def parse_catalog(raw: str) -> tuple[Example, ...]:
    data = json.loads(raw)
    if (not isinstance(data, dict) or data.get("schema") != 1
            or not isinstance(data.get("items"), list) or len(data["items"]) > 250):
        raise ValueError("Invalid example catalog")
    entries = []
    seen = set()
    for record in data["items"]:
        try:
            item = Example(**record)
        except TypeError:
            raise ValueError("Invalid example record") from None
        if not _valid_path(item.path) or item.path in seen:
            raise ValueError("Invalid or duplicate example path")
        if item.section == "06-neb":
            if (not item.path.endswith("/initial/POSCAR") or not _valid_path(item.final)
                    or item.final != item.path.replace("/initial/", "/final/")):
                raise ValueError("Invalid NEB pair")
        elif item.final:
            raise ValueError("Unexpected endpoint")
        if (type(item.sites) is not int or not 0 < item.sites <= 10000
                or not all(isinstance(v, str) and 0 < len(v) <= 350
                           for v in (item.formula, item.name_en, item.name_zh,
                                     item.guide_zh, item.guide_en))):
            raise ValueError("Invalid example metadata")
        seen.add(item.path)
        entries.append(item)
    for item in entries:
        if item.bulk and (item.section != "03-surfaces" or not _valid_path(item.bulk)
                          or not item.bulk.startswith("02-bulk/") or item.bulk not in seen):
            raise ValueError("The parent crystal must be a listed bulk example.")
    return tuple(entries)


def read_catalog(root: Path) -> tuple[Example, ...]:
    path = root / "catalog.json"
    if path.is_symlink() or path.stat().st_size > 256 * 1024:
        raise ValueError("Invalid example catalog")
    return parse_catalog(path.read_text(encoding="utf-8"))


def example_parent(filepath, atoms):
    """Resolve an explicit teaching pair, never guess a bulk from a formula."""
    if not filepath or Path(filepath).parent.name != "03-surfaces":
        return None
    try:
        root = examples_dir()
        name = Path(filepath).resolve().relative_to(root.resolve()).as_posix()
        catalog = read_catalog(root)
        item = next(e for e in catalog if e.path == name and e.bulk)
        bulk = next(e for e in catalog if e.path == item.bulk)
        from vaspen.core.file_io import FileIO
        from vaspen.core.symmetry import symmetrize

        ref = FileIO.read(bulk.file(root))
        if (len(atoms) == item.sites and len(ref) == bulk.sites
                and set(ref.numbers) == set(atoms.numbers) and ref.pbc.all()):
            return symmetrize(ref, cell_type="conventional")
    except (StopIteration, OSError, ValueError, RuntimeError):
        pass
    return None
