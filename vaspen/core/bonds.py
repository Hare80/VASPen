"""Chemical bond detection for structures (pure functions, no Qt).

Bond connectivity lives here — not in the viewport — so the data model
(StructureModel) can own a persistent bond list. Rules (auto-connectivity,
materials convention):

- Covalent bond when the interatomic distance is below the sum of the
  covalent radii times a tolerance (radii capped so heavy metals like Ba
  do not bond to everything).
- Ionic contact between metal/non-metal pairs within the maximum length.
- Distances are minimum-image (periodic boundary aware).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
from ase.data import atomic_numbers, covalent_radii
from ase.geometry import find_mic

# Bond detection constants
BOND_TOLERANCE = 1.15   # covalent bond if d < (r1 + r2) * tolerance
                        # (1.15 catches long single bonds like the O–O
                        # peroxide bond at ratio 1.11 while H-bonds
                        # (~2.0 ratio) and capped metal–metal distances
                        # stay unbonded)
BOND_MAX_LENGTH = 3.0   # global maximum bond / contact length
MAX_BOND_RADIUS = 1.35  # cap covalent radius used for bond detection
                        # (heavy metals like Ba=2.15 would otherwise bond
                        # to everything)
MIN_BOND_RADIUS = 0.37  # floor: H's tabulated covalent radius (0.31)
                        # underestimates its bonding radius — the floor
                        # keeps H–H (~0.74 Å, ratio 1.19) and X–H bonds
                        # inside the detection threshold
SHELL_GAP_RATIO = 1.1   # relative gap that separates coordination shells
                        # (metal–metal pairs in periodic structures bond
                        # only within the first shell — see
                        # _metal_shell_cutoffs)
SHELL_SCAN_LENGTH = 6.0  # neighbor range scanned for the shell gap
                         # (must reach the 2nd/3rd shells)

# Pauling electronegativity for non-metal detection (ionic-contact rule).
# Pairs metal↔non-metal within BOND_MAX_LENGTH are drawn as contacts
# (e.g. Ba–O 2.83 Å in perovskites), while metal–metal pairs are not.
ELECTRONEGATIVITY: dict[str, float] = {
    "H": 2.20, "He": 0.0, "B": 2.04, "C": 2.55, "N": 3.04, "O": 3.44,
    "F": 3.98, "Ne": 0.0, "Si": 1.90, "P": 2.19, "S": 2.58, "Cl": 3.16,
    "Ge": 2.01, "As": 2.18, "Se": 2.55, "Br": 2.96, "Kr": 3.00,
    "Te": 2.10, "I": 2.66, "Xe": 2.60, "At": 2.20,
}
EN_NONMETAL_THRESHOLD = 2.0


@dataclass(frozen=True)
class Bond:
    """A chemical bond between atom indices ``i`` and ``j`` (invariant: i < j).

    Args:
        i, j: Atom indices in the parent structure.
        order: 1 = single, 2 = double, 3 = triple, 4 = aromatic.
    """

    i: int
    j: int
    order: int = 1

    def __post_init__(self) -> None:
        if self.i > self.j:
            i, j = self.i, self.j
            object.__setattr__(self, "i", j)
            object.__setattr__(self, "j", i)


def _is_nonmetal(symbol: str) -> bool:
    """True if the element is a non-metal (Pauling EN ≥ 2.0).

    Unknown elements default to metallic behavior (EN < 2.0).
    """
    return ELECTRONEGATIVITY.get(symbol, 1.5) >= EN_NONMETAL_THRESHOLD


def infer_bond_order(distance: float, r1: float, r2: float) -> int:
    """Infer the bond order from the length relative to the sum of the
    covalent radii (distance / (r1 + r2)).

    Calibrated on reference geometries: C≡O 0.81, N≡N 0.80, C≡C 0.78
    (triple); C=C 0.88 (double); C–C 0.995, C–O 1.0 (single). Aromatic
    bonds are indistinguishable from single bonds by length alone —
    they stay order 1 and are set manually.
    """
    ratio = distance / (r1 + r2)
    if ratio <= 0.82:
        return 3
    if ratio <= 0.90:
        return 2
    return 1


def mic_vector(
    i: int,
    j: int,
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: tuple[bool, bool, bool],
) -> np.ndarray:
    """Minimum-image vector from atom i to atom j for bond DRAWING.

    Enumerates all 27 lattice translations and picks the shortest.
    On exact half-cell ties (e.g. Ti–O = 2.0 Å in a 4.0 Å cell), both
    images are equally short — prefer the one whose endpoint lies
    INSIDE the home cell, so the bond connects to the displayed atom
    instead of its periodic image outside the cell (which reads as a
    bond "to the boundary").
    """
    return mic_vectors(positions[[i]], positions[[j]], cell, pbc)[0]


def mic_vectors(
    starts: np.ndarray, ends: np.ndarray, cell: np.ndarray,
    pbc: tuple[bool, bool, bool],
) -> np.ndarray:
    """Compute the drawing vectors for a whole frame in the original tie order."""
    delta = np.asarray(ends - starts, dtype=np.float64)
    if not any(pbc) or not len(delta):
        return delta

    inv_cell = np.linalg.inv(cell)
    ranges = [(-1, 0, 1) if periodic else (0,) for periodic in pbc]
    shifts = np.asarray(list(product(*ranges))) @ cell
    best = delta + shifts[0]
    lengths = np.linalg.norm(best, axis=1)
    # Iterate the at most 27 translations, not the often thousands of bonds.
    # Use bounded working memory and preserve the scalar 1e-9 tie tolerance.
    for shift in shifts[1:]:
        candidate = delta + shift
        distances = np.linalg.norm(candidate, axis=1)
        update = distances < lengths - 1e-9
        ties = np.abs(distances - lengths) <= 1e-9
        if ties.any():
            frac = (starts[ties] + candidate[ties]) @ inv_cell
            update[ties] = np.all((frac >= 0.0) & (frac < 1.0), axis=1)
        best[update] = candidate[update]
        lengths[update] = distances[update]
    return best


def _pair_distances(positions: np.ndarray, cell: np.ndarray, pbc) -> np.ndarray:
    """Distances for connectivity, without allocating all 27 pair-vector images."""
    xyz = np.asarray(positions, dtype=np.float64)
    n = len(xyz)
    diagonal = np.diag(cell)
    distances = np.zeros((n, n), dtype=np.float64)
    if not any(pbc) or np.array_equal(cell, np.diag(diagonal)):
        # For an axis-aligned cell the three nearest translations are independent.
        for axis, width in enumerate(diagonal):
            offset = np.subtract.outer(xyz[:, axis], xyz[:, axis])
            if pbc[axis] and width != 0:
                offset -= np.rint(offset / width) * width
            np.square(offset, out=offset)
            distances += offset
        return np.sqrt(distances, out=distances)

    # Keep ASE's general minimum-image implementation for oblique cells.
    # Chunk the pairs to bound temporary image arrays. In a tilted,
    # partially periodic cell ASE can wrap +d and -d differently when
    # positions lie outside the cell. Preserve its directed distances
    # for the two per-atom shell scans instead of assuming symmetry.
    rows, cols = np.triu_indices(n, k=1)
    block = 8192
    for pos in range(0, len(rows), block):
        i = rows[pos:pos + block]
        j = cols[pos:pos + block]
        vectors = xyz[j] - xyz[i]
        _, lengths = find_mic(vectors, cell, pbc=pbc)
        distances[i, j] = lengths
        distances[j, i] = lengths if all(pbc) else find_mic(-vectors, cell, pbc=pbc)[1]
    return distances


#: Largest atom count for automatic bond detection (see find_bonds).
MAX_AUTO_BOND_ATOMS = 1000


def find_bonds(
    positions: np.ndarray,
    symbols: list[str],
    cell: np.ndarray,
    pbc: tuple[bool, bool, bool],
) -> list[Bond]:
    """Find covalent bonds / ionic contacts between atoms (periodic-aware).

    Args:
        positions: Cartesian positions (N×3).
        symbols: Element symbols (N).
        cell: 3×3 cell matrix.
        pbc: Periodic boundary flags.

    Returns:
        List of :class:`Bond` (single order) in (i, j) pair order.

    Automatic detection retains the existing size limit. Manual bonds
    remain available regardless of structure size.
    """
    n = len(positions)
    if n < 2 or n > MAX_AUTO_BOND_ATOMS:
        return []

    radii = np.clip([covalent_radii[atomic_numbers[s]] for s in symbols],
                    MIN_BOND_RADIUS, MAX_BOND_RADIUS)
    nonmetals = np.asarray([_is_nonmetal(s) for s in symbols])
    periodic = any(pbc)
    dists = _pair_distances(positions, cell, pbc)
    i, j = np.nonzero(np.triu((dists > 0.3) & (dists <= BOND_MAX_LENGTH), k=1))
    d = dists[i, j]
    total_radius = radii[i] + radii[j]
    bonded = (d < total_radius * BOND_TOLERANCE) | (nonmetals[i] != nonmetals[j])
    metallic = ~(nonmetals[i] | nonmetals[j])
    if periodic and metallic.any():
        cutoffs = _metal_shell_cutoffs(dists, nonmetals, periodic)
        bonded[metallic] = d[metallic] < np.minimum(
            cutoffs[i[metallic]], cutoffs[j[metallic]])
    # Build Python objects only for actual bonds. Keep stable pair ordering.
    return [
        Bond(int(a), int(b), infer_bond_order(float(distance), float(radii[a]),
                                              float(radii[b])))
        for a, b, distance in zip(i[bonded], j[bonded], d[bonded])
    ]


def _metal_shell_cutoffs(
    dists: np.ndarray,
    nonmetals: np.ndarray,
    periodic: bool,
) -> np.ndarray:
    """Per-atom first-shell cutoffs for metallic atoms (periodic only).

    In crystals the coordination shells define the bonds: a global
    tolerance cannot separate e.g. the bcc second-neighbor shell at
    2.87 Å from the fcc Al nearest neighbor at 2.86 Å. For each
    metallic atom the sorted neighbor distances (up to
    SHELL_SCAN_LENGTH) are scanned for the first relative gap ≥
    SHELL_GAP_RATIO; the cutoff is the midpoint of the two shells
    (BOND_MAX_LENGTH when no gap exists — dense alloys without a
    distinct shell structure). Non-periodic structures return
    BOND_MAX_LENGTH for every atom (molecules keep the tolerance rule).
    """
    cutoffs = np.full(len(dists), BOND_MAX_LENGTH, dtype=float)
    if not periodic:
        return cutoffs
    for i in np.flatnonzero(np.logical_not(nonmetals)):
        row = dists[i]
        ds = np.sort(row[(row > 0.3) & (row <= SHELL_SCAN_LENGTH)])
        gaps = np.flatnonzero(ds[1:] >= ds[:-1] * SHELL_GAP_RATIO)
        if gaps.size:
            k = gaps[0]
            cutoffs[i] = (ds[k] + ds[k + 1]) / 2.0
    return cutoffs
