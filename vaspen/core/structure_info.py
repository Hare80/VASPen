"""Read-only crystal metadata for thumbnail inspection and import."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from ase import Atoms

from vaspen.core.bonds import Bond, find_bonds
from vaspen.core.file_io import extract_fixed_flags, extract_occupancy
from vaspen.core.symmetry import analyze


@dataclass(frozen=True)
class Inspection:
    atoms: Atoms
    bonds: list[Bond]
    fixed: np.ndarray | None
    group: str
    number: int | None
    lattice: tuple[float, ...] | None
    volume: float | None
    density: float | None
    disordered: bool


def inspect_structure(atoms: Atoms, group: str = "", number: int | None = None) -> Inspection:
    """Prepare non-graphical preview data without touching the active model."""
    if not len(atoms) or not np.isfinite(atoms.positions).all():
        raise ValueError("Invalid structure")
    full_cell = atoms.cell.rank == 3
    periodic = full_cell and bool(atoms.pbc.all())
    disordered = extract_occupancy(atoms) is not None
    bonds = find_bonds(atoms.positions, atoms.get_chemical_symbols(),
                       atoms.cell.array if full_cell else np.eye(3), tuple(atoms.pbc))
    if not group and periodic and not disordered:
        try:
            info = analyze(atoms, symprec=0.01)
        except (ValueError, RuntimeError, ArithmeticError):
            info = None
        if info:
            group, number = info.international, info.number
    lattice = tuple(float(v) for v in atoms.cell.cellpar()) if full_cell else None
    volume = atoms.get_volume() if full_cell else None
    density = None
    if periodic and volume and not disordered:
        density = float(atoms.get_masses().sum()) * 1.66053906660 / volume
    return Inspection(atoms, bonds, extract_fixed_flags(atoms), group, number,
                      lattice, volume, density, disordered)
