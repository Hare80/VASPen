"""Image wrapping, precise film geometry and repeat cuts on a known copper bulk."""

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, fcc111, molecule
from ase.neighborlist import neighbor_list

from vaspen.core.cell_geometry import (
    film_geometry, molecule_box, needs_bulk_reference, resize_film, suggested_film, wrap_positions,
)
from vaspen.core.structure import StructureModel
from vaspen.core.surface import SurfaceCutter, iter_slabs, rebox_slab, slab_count


def test_wrap_only_periodic_axes_is_idempotent_and_undoable():
    cell = [[3., 0, 0], [1, 4., 0], [.7, .2, 15.]]
    fractional = np.array([[1.2, -.3, -2.3], [-1., 2.1, 3.4], [.5, .7, .3]])
    src = Atoms("Cu3", cell=cell, scaled_positions=fractional, pbc=(True, True, False))
    model = StructureModel(src.copy())
    model.set_magmom(0, 2.0)
    model.set_fixed(1, [True, False, True])
    model.select_atom(1)
    model.add_bond(0, 2, 2)
    before = (model.bonds, model.fixed_flags.copy(), model.magmoms.copy())
    assert model.wrap_into_cell() == 2
    assert model.wrap_into_cell() == 0
    f = model.atoms.get_scaled_positions(wrap=False)
    assert np.allclose(f[:, 2], fractional[:, 2])
    assert np.allclose(f[:, :2], [[.2, .7], [0., .1], [.5, .7]])
    assert model.bonds == before[0] and model.selected_index == 1
    assert np.array_equal(model.fixed_flags, before[1])
    assert np.allclose(model.magmoms, before[2], equal_nan=True)
    model.undo()
    assert np.allclose(model.positions, src.positions)
    model.redo()
    assert np.allclose(model.atoms.get_scaled_positions(wrap=False), f)


def test_nonperiodic_molecule_never_wrapped_without_box():
    src = molecule("H2O")
    with pytest.raises(ValueError):
        wrap_positions(src)
    cube = molecule_box(src, 4.0, cubic=True)
    assert np.ptp(cube.cell.lengths()) == pytest.approx(0.)
    assert min(cube.positions.min(0)) == pytest.approx(4.)
    custom = molecule_box(src, lengths=[11, 12, 13])
    assert np.allclose(custom.positions.min(0) + custom.positions.max(0), [11, 12, 13])
    assert np.allclose(src.get_all_distances(), custom.get_all_distances())
    for invalid in ([1, 1, 1], [20, float("nan"), 10], [-1, 10, 10]):
        with pytest.raises(ValueError):
            molecule_box(src, lengths=invalid)


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("perpendicular", [True, False])
def test_sheared_film_rejoins_split_layers_and_preserves_geometry(axis, perpendicular):
    original = np.array([[.5, .3, 18], [1., .4, 18], [2., .5, 20.2], [2., .5, 21.7]])
    cell = np.roll(np.array([[4., 0., 0.], [.5, 3., 0.], [2., -1., 20.]]),
                   axis - 2, axis=0)
    split = original.copy()
    split[2:] -= cell[axis]
    src = Atoms("Cu4", cell=cell, positions=split, pbc=True)
    source = src.copy()
    src.rotate(24, (1., 2., 3.), rotate_cell=True)
    source.positions[:] = original
    source.rotate(24, (1., 2., 3.), rotate_cell=True)
    reference = src.positions.copy()
    info = suggested_film(src)
    assert info.axis == axis
    assert info.thickness == pytest.approx(3.7)
    assert info.gap == pytest.approx(16.3)
    dest = resize_film(src, 14., perpendicular=perpendicular)
    assert np.allclose(reference, src.positions)
    assert dest.cell[axis] @ info.normal == pytest.approx(17.7)
    assert np.allclose(dest.positions - dest.positions[:1], source.positions - source.positions[:1])
    assert (dest.positions @ info.normal).min() == pytest.approx(7.)
    assert (dest.positions @ info.normal).max() == pytest.approx(10.7)
    for idx in set(range(3)) - {axis}:
        assert np.array_equal(dest.cell[idx], src.cell[idx])
        assert dest.cell[axis] @ dest.cell[idx] == pytest.approx(
            0 if perpendicular else src.cell[axis] @ src.cell[idx], abs=1e-8)


def test_wide_film_not_folded_in_half_by_small_intralayer_gaps():
    z = [19., 19., 1., 3., 5., 7., 9., 11.]
    slab = Atoms("Cu8", positions=[[0, 0, h] for h in z], cell=[3, 3, 20], pbc=True)
    result = rebox_slab(slab, 10.)
    assert np.ptp(result.positions[:, 2]) == pytest.approx(12.)
    assert result.cell[2, 2] == pytest.approx(22.)
    assert np.allclose(np.diff(result.positions[1:, 2]), 2.)


def test_two_dimensional_sheet_completes_only_missing_axis():
    source = Atoms("C2", positions=[[0., 0, 1.3], [.2, .1, 1.7]],
                   cell=[[2.4, 0, 0], [-1.2, 2.1, 0], [0, 0, 0]], pbc=(True, True, False))
    dest = rebox_slab(source, 12.)
    assert np.allclose(dest.cell[:2], source.cell[:2])
    assert np.array_equal(dest.pbc, source.pbc)
    assert np.allclose(dest.positions[:, 2], [6., 6.4])
    assert dest.cell[2, 2] == pytest.approx(12.4)
    assert not source.cell[2].any()
    with pytest.raises(ValueError):
        rebox_slab(source, 12., axis=0)


def test_keep_existing_nonperiodic_layers_and_reject_bad_geometry():
    src = Atoms("Cu2", positions=[[0, 0, 1], [0, 0, 19]], cell=[2, 2, 20], pbc=[1, 1, 0])
    assert film_geometry(src, 2).thickness == pytest.approx(18.)
    assert film_geometry(src, 2, join=True).thickness == pytest.approx(2.)
    for vacuum in [0, -1, np.nan, np.inf]:
        with pytest.raises(ValueError):
            rebox_slab(src, vacuum)
    with pytest.raises(ValueError):
        rebox_slab(Atoms(cell=[2, 2, 2], pbc=True), 15.)


def test_reboxing_preserves_mixed_site_metadata_and_manual_bonds(disordered_atoms):
    model = StructureModel(disordered_atoms)
    assert model.has_disorder
    composition, bonds = model.composition(), model.bonds
    model.apply_cell_geometry(rebox_slab(model.atoms, 17.))
    assert model.composition() == composition and model.bonds == bonds
    model.undo()
    assert model.has_disorder and model.composition() == composition


def test_vacuum_input_without_parent_cannot_silently_repeat_the_film():
    film = fcc111("Cu", size=(3, 3, 4), a=3.61, vacuum=12.)
    for periodic in (False, True):
        film.pbc[2] = periodic
        assert needs_bulk_reference(film)
        with pytest.raises(ValueError, match="parent bulk"):
            SurfaceCutter(StructureModel(film)).slabs((2, 1, 1))
        with pytest.raises(ValueError, match="parent bulk"):
            next(iter_slabs(film, (1, 1, 1)))
        with pytest.raises(ValueError, match="parent bulk"):
            slab_count(film, (0, 0, 1))


@pytest.mark.parametrize("hkl", [(0, 0, 1), (1, 0, 0), (1, 1, 0), (1, 1, 1),
                                 (2, 1, 0), (2, 1, 1), (-1, 1, 1)])
def test_second_copper_cut_uses_parent_and_preserves_stacking(hkl):
    parent = StructureModel(bulk("Cu", "fcc", a=3.61, cubic=True))
    film = SurfaceCutter(parent).cut((1, 1, 1), 4, 24.)
    assert film.bulk_reference is not None
    for row in SurfaceCutter(film).slabs(hkl, 4, 15.):
        slab = row.atoms
        geom = film_geometry(slab, 2)
        assert geom.gap == pytest.approx(15.)
        assert geom.next_gap < 3.0
        assert slab.cell[2, 2] < 35.
        assert slab.cell.volume > 0.
        assert np.linalg.det(slab.cell.array) > 0.
        ids, lengths = neighbor_list("id", slab, 2.75)
        counts = np.bincount(ids, minlength=len(slab))
        assert np.allclose(lengths, 3.61 / np.sqrt(2.), atol=1e-5)
        assert counts.max() == 12
        if hkl in ((0, 0, 1), (1, 0, 0)):
            assert counts.min() == 8
        if hkl == (1, 1, 1):
            assert counts.min() == 9


def test_equivalent_miller_indices_do_not_halve_thickness():
    cutter = SurfaceCutter(StructureModel(bulk("Cu", "fcc", a=3.61, cubic=True)))
    a = cutter.cut((1, 1, 1), 4, 15.)
    b = cutter.cut((2, 2, 2), 4, 15.)
    assert a.n_atoms == b.n_atoms and np.allclose(a.cell, b.cell)
