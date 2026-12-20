"""Geometry of periodic images, molecule boxes and finite films.

ASE stores the direct lattice vectors as rows. All film distances below
are measured perpendicular to the two in-plane vectors, also in tilted
or rotated cells. No operation changes the atom order.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from ase import Atoms


def _positions(atoms: Atoms) -> np.ndarray:
    xyz = atoms.positions
    if not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError("A non-empty structure with finite positions is required.")
    return xyz


def wrap_positions(atoms: Atoms) -> Atoms:
    """Move atoms by lattice translations along periodic axes only."""
    xyz = _positions(atoms)
    axes = atoms.pbc
    cell = atoms.cell.array
    if (not axes.any() or not np.isfinite(cell).all()
            or np.linalg.matrix_rank(cell[axes]) < axes.sum()):
        raise ValueError("Independent periodic lattice vectors are required.")
    complete = atoms.cell.complete().array
    if np.linalg.matrix_rank(complete) != 3:
        raise ValueError("Invalid lattice.")
    frac = np.linalg.solve(complete.T, xyz.T).T[:, axes]
    # Fractional round-off at a face must not move a site to the far face.
    shifts = np.floor(frac + 1e-12)
    result = atoms.copy()
    result.positions[:] = xyz - shifts @ cell[axes]
    return result


def molecule_box(atoms: Atoms, padding: float = 5.0, *, cubic: bool = False,
                 lengths=None) -> Atoms:
    """Place a molecule at a box center without changing its orientation."""
    xyz = _positions(atoms)
    span = np.ptp(xyz, axis=0)
    if lengths is None:
        if not np.isfinite(padding) or padding <= 0:
            raise ValueError("Padding must be positive and finite.")
        box = span + 2.0 * float(padding)
        if cubic:
            box[:] = box.max()
    else:
        box = np.asarray(lengths, dtype=float)
        if box.shape != (3,) or not np.isfinite(box).all() or np.any(box <= span):
            raise ValueError("The box must be larger than the molecule in all directions.")
    out = atoms.copy()
    out.set_cell(np.diag(box))
    out.set_pbc(True)
    out.translate((box - span) * 0.5 - xyz.min(axis=0))
    return out


@dataclass(frozen=True)
class Film:
    axis: int
    normal: np.ndarray
    height: float
    thickness: float
    gap: float
    next_gap: float
    shifts: np.ndarray

    @property
    def prominent_gap(self) -> bool:
        # A cue for asking the user about the input, never a license to
        # infer parent-crystal coordinates or delete layers.
        return self.gap >= 6.0 and self.gap > 2.0 * self.next_gap


def film_geometry(atoms: Atoms, axis: int, *, join: bool | None = None) -> Film:
    """Measure an existing sheet and locate an optional periodic seam."""
    if axis not in (0, 1, 2):
        raise ValueError("Choose lattice vector a, b or c.")
    xyz = _positions(atoms)
    cell = atoms.cell.array
    if not np.isfinite(cell).all():
        raise ValueError("Invalid lattice.")
    i, j = (axis + 1) % 3, (axis + 2) % 3
    if not (atoms.pbc[i] and atoms.pbc[j]):
        raise ValueError("A film needs two periodic in-plane directions.")
    normal = np.cross(cell[i], cell[j])
    area = float(np.linalg.norm(normal))
    if area < 1e-10:
        raise ValueError("The two in-plane vectors must span a plane.")
    normal /= area
    height = float(cell[axis] @ normal)
    if height < 0:
        normal *= -1
        height *= -1
    if height < 1e-9 and (atoms.pbc[axis] or np.linalg.norm(cell[axis]) > 1e-9):
        raise ValueError("The selected cell has zero perpendicular height.")
    z = xyz @ normal
    use_periodic = atoms.pbc[axis] if join is None else join
    shifts = np.zeros(len(atoms))
    if use_periodic and height > 1e-9:
        # Include the last-to-first gap. Put the seam in the middle of
        # the widest empty interval, never at an arbitrary z=0.5 split.
        ordered = np.sort(np.remainder(z, height))
        gaps = np.diff(np.r_[ordered, ordered[0] + height])
        largest = int(np.argmax(gaps))
        seam = ordered[largest] + 0.5 * gaps[largest]
        shifts = np.floor((z - seam) / height)
        shifts -= np.rint(np.median(shifts))
        z = z - shifts * height
        second = float(np.partition(gaps, -2)[-2]) if len(gaps) > 1 else 0.0
    else:
        second = float(np.diff(np.sort(z)).max(initial=0.0))
    thickness = float(np.ptp(z))
    return Film(axis, normal, height, thickness, height - thickness, second, shifts)


def film_axes(atoms: Atoms) -> list[int]:
    """All choices with two periodic in-plane vectors."""
    return [axis for axis in (2, 1, 0)
            if atoms.pbc[(axis + 1) % 3] and atoms.pbc[(axis + 2) % 3]]


def suggested_film(atoms: Atoms) -> Film:
    axes = film_axes(atoms)
    if not axes:
        raise ValueError("A film needs two periodic in-plane directions.")
    return max((film_geometry(atoms, axis) for axis in axes), key=lambda info: info.gap)


def needs_bulk_reference(atoms: Atoms) -> bool:
    """Flag explicit 2D periodicity or a large isolated gap for review."""
    return not bool(atoms.pbc.all()) or suggested_film(atoms).prominent_gap


def join_film(atoms: Atoms, geometry: Film) -> Atoms:
    """Reassemble split layers using complete original lattice vectors."""
    result = atoms.copy()
    result.positions[:] -= geometry.shifts[:, None] * atoms.cell[geometry.axis]
    return result


def resize_film(atoms: Atoms, vacuum: float, *, axis: int | None = None,
                join: bool | None = None, perpendicular: bool = False) -> Atoms:
    """Set total surface-to-image vacuum and center along the face normal."""
    if not np.isfinite(vacuum) or vacuum <= 0:
        raise ValueError("Vacuum must be positive and finite.")
    if axis is None:
        axis = suggested_film(atoms).axis
    geom = film_geometry(atoms, axis, join=join)
    out = join_film(atoms, geom)
    n = geom.normal
    height = geom.thickness + float(vacuum)
    cell = atoms.cell.array.copy()
    # Retain the in-plane shift (shear) of the third lattice vector by
    # default. Only the normal component determines the empty spacing.
    if perpendicular:
        cell[axis] = height * n
    else:
        cell[axis] += (height - geom.height) * n
    out.set_cell(cell, scale_atoms=False)
    out.translate((0.5 * float(vacuum) - (out.positions @ n).min()) * n)
    return out
