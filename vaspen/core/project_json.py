"""Portable project metadata, kept separate from remote service responses."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile


def write_json(path: Path, document: dict) -> None:
    """Publish complete UTF-8 JSON in one rename. Never truncate the previous card."""
    encoded = json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
                dir=path.parent, prefix=f".{path.name}.", suffix=".tmp",
                mode="w", encoding="utf-8", newline="\n", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(encoded)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def validate_entries(manifest: dict, statuses: tuple[str, ...]) -> None:
    """Validate v1 location fields before any manifest-driven file operation.

    Older Windows projects may have backslashes in structure references.
    Normalize them on read, with no migration or write required on open.
    """
    for group, field in (("structures", "file"), ("runs", "dir")):
        entries = manifest.setdefault(group, [])
        if not isinstance(entries, list):
            raise ValueError(f"Invalid project {group} list")
        seen = set()
        locations = set()
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError(f"Invalid project {group} entry")
            key = entry.get("id")
            if not isinstance(key, str) or not key.strip() or key in seen:
                raise ValueError(f"Missing or duplicate {group} identifier")
            seen.add(key)
            value = entry.get(field)
            if not isinstance(value, str):
                raise ValueError(f"Missing {group} path")
            normalized = value.replace("\\", "/")
            parts = normalized.split("/")
            if group == "structures" and len(parts) == 2 and parts[0] == "structures":
                parts = parts[1:]
            if (len(parts) != 1 or not parts[0].strip() or parts[0].endswith((".", " "))
                    or ":" in normalized or "\x00" in normalized):
                raise ValueError(f"Invalid relative {group} path")
            location = os.path.normcase(normalized)
            if location in locations:
                raise ValueError(f"Duplicate {group} location")
            locations.add(location)
            if group == "runs":
                entry.setdefault("status", "inputs-ready")
                if entry["status"] not in statuses:
                    raise ValueError("Invalid run status")
            elif "/" not in normalized:
                raise ValueError("Expected a file under structures/")
            entry[field] = normalized
