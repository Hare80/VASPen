"""Performance invariants for structure loading and inspection.

No wall-time cutoffs: these tests also run on software-only Qt workers.
"""

from itertools import product

import numpy as np
import pytest
from ase import Atoms
from ase.geometry import get_distances
from PySide6.QtCore import Qt

from vaspen.core.bonds import Bond, _pair_distances, mic_vectors
from vaspen.core.project import Project
from vaspen.core.structure import StructureModel
from vaspen.ui.project_panel import ProjectPanel
from vaspen.ui.structure_tree import StructureTreePanel
from vaspen.ui.viewport3d import Viewport3D, _cylinder_verts


@pytest.mark.parametrize("pbc", [(False,) * 3, (True,) * 3, (True, False, True)])
@pytest.mark.parametrize("oblique", [False, True])
def test_distance_fast_path_matches_ase(pbc, oblique):
    # More than one triangle block. Include atoms outside the unit cell.
    rng = np.random.default_rng(43)
    cell = np.diag([9.0, 10.0, 11.0])
    if oblique:
        cell[1, 0] = 4.3
        cell[2, :2] = [-3.1, 1.65]
    positions = rng.uniform(-0.5, 1.5, size=(135, 3)) @ cell
    _, expected = get_distances(positions, positions, cell=cell, pbc=pbc)
    np.testing.assert_allclose(_pair_distances(positions, cell, pbc), expected,
                               rtol=1e-12, atol=1e-12)


def test_minimum_image_rounding_and_ties_across_batches():
    cell = np.diag([4.0, 4.0, 8.0])
    starts = np.array([[0., 0., 0.], [2., 0., 0.], [3.9, 0., 7.9]])
    ends = np.array([[2., 0., 0.], [0., 0., 0.], [.1, 0., .1]])
    result = mic_vectors(starts, ends, cell, (True, True, False))
    np.testing.assert_allclose(result, [[2., 0., 0.], [-2., 0., 0.], [.2, 0., -7.8]])


def test_minimum_images_match_shortest_of_allowed_translations():
    rng = np.random.default_rng(17)
    cell = np.array([[6., 0., 0.], [2.1, 5., 0.], [-0.4, 1.3, 9.]])
    starts, ends = rng.random((2, 64, 3)) @ cell
    for flags in product((False, True), repeat=3):
        shifts = np.array(list(product(*[(-1, 0, 1) if f else (0,) for f in flags]))) @ cell
        all_vectors = ends - starts + shifts[:, None]
        closest = np.linalg.norm(all_vectors, axis=2).argmin(axis=0)
        np.testing.assert_allclose(mic_vectors(starts, ends, cell, flags),
                                   all_vectors[closest, np.arange(len(starts))])


def test_cylinder_batch_matches_individual_draws():
    rng = np.random.default_rng(8)
    starts, ends, left, right = rng.random((4, 21, 3))
    ends[7] = starts[7]
    actual = _cylinder_verts(starts, ends, .12, lateral_offset=-.09,
                             color_i=left, color_j=right)
    expected = np.concatenate([
        _cylinder_verts(a[None, :], b[None, :], .12, lateral_offset=-.09,
                        color_i=c, color_j=d)
        for a, b, c, d in zip(starts, ends, left, right)])
    np.testing.assert_array_equal(actual, expected)


def test_mixed_bonds_keep_picking_ranges_and_depth_centers(qtbot):
    view = Viewport3D()
    qtbot.addWidget(view)
    atoms = Atoms("CHONSi", positions=np.arange(15).reshape(-1, 3) * .1)
    bonds = [Bond(0, 1, 3), Bond(1, 2), Bond(2, 2, 2), Bond(2, 3, 4), Bond(3, 4, 2)]
    view.set_structure(atoms, bonds=bonds)
    assert [n for _, n in view._bond_ranges] == [216, 72, 0, 432, 144]
    for i, (first, size) in enumerate(view._bond_ranges):
        if not size:
            assert np.isnan(view._bond_centers[i]).all()
        else:
            actual = view._bond_verts[first:first + size, :3].mean(axis=0, dtype=np.float64)
            np.testing.assert_allclose(view._bond_centers[i], actual, atol=1e-6)
    view.set_structure(None)
    assert not len(view._bond_centers)


def test_large_table_reads_visible_values_and_preserves_constraints(qtbot):
    atoms = Atoms("C" * 4000, positions=np.zeros((4000, 3)))
    model = StructureModel(atoms)
    panel = StructureTreePanel(model)
    qtbot.addWidget(panel)
    table = panel._table.model()
    assert table.rowCount() == 4000
    assert table.index(3999, 0).data() == "4000"
    assert table.setData(table.index(3999, 2), "2.345678")
    assert table.index(3999, 2).data(Qt.ToolTipRole) == "2.345678"
    model.undo()
    assert table.index(3999, 2).data() == "0.000000"
    model.set_selection({1, 2, 3, 3999})
    assert {i.row() for i in panel._table.selectionModel().selectedRows()} == {1, 2, 3, 3999}


def test_project_only_lists_inspected_runs(qtbot, tmp_path, monkeypatch):
    project = Project.create(tmp_path / "demo", "Demo")
    for i in range(16):
        project.add_run(f"scf-{i}", "scf", {}, "c", "test", "gui")
    calls = []
    run_files = project.run_files

    def track(run_id):
        calls.append(run_id)
        return run_files(run_id)

    monkeypatch.setattr(project, "run_files", track)
    panel = ProjectPanel()
    qtbot.addWidget(panel)
    panel.set_project(project)
    assert calls == ["016-scf-15"]
    first = panel._tree.topLevelItem(1).child(0)
    assert first.childCount() == 0
    first.setExpanded(True)
    assert calls[-1] == "001-scf-0"
    assert first.childCount() == 1
    calls.clear()
    panel.refresh()
    assert set(calls) == {"001-scf-0", "016-scf-15"}
    assert panel._tree.topLevelItem(1).child(0).isExpanded()
