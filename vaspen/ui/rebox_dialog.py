"""Preview a centered film with a precisely measured normal vacuum."""

from __future__ import annotations

import numpy as np
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QFormLayout, QHBoxLayout, QMessageBox,
    QVBoxLayout, QWidget,
)

from vaspen.core.cell_geometry import film_axes, film_geometry, suggested_film
from vaspen.core.structure import StructureModel
from vaspen.core.surface import rebox_slab
from vaspen.ui.cell_preview import CellPreview, actions, distance_spin
from vaspen.ui.structure_preview import plain, strong
from vaspen.utils.config import AppConfig


class ReBoxDialog(QDialog):
    """Set total gap, using the surface normal even in a tilted cell."""

    def __init__(self, model: StructureModel, parent=None):
        super().__init__(parent)
        self._model = model
        self._config = AppConfig()
        self.result_atoms = self._candidate = None
        self.setWindowTitle(self.tr("Re-box Slab"))
        self.setModal(True)
        self.resize(870, 545)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        body = QHBoxLayout()
        body.setSpacing(16)
        layout.addLayout(body, 1)
        left = QWidget()
        left.setMaximumWidth(380)
        panel = QVBoxLayout(left)
        panel.setContentsMargins(0, 0, 0, 0)
        panel.setSpacing(12)
        panel.addWidget(strong(plain(self.tr("Adjust slab vacuum")), 5))
        panel.addWidget(plain(self.tr(
            "The total gap between periodic images is measured perpendicular to the film. "
            "Half of the gap is placed on each side."), role="muted", wrap=True))
        body.addWidget(left, 4)
        form = QFormLayout()
        self._axis = QComboBox()
        for i in film_axes(model.atoms):
            plane = ("bc", "ca", "ab")[i]
            self._axis.addItem(self.tr("{} plane · adjust {}").format(plane, "abc"[i]), i)
        try:
            preferred = suggested_film(model.atoms).axis
            self._axis.setCurrentIndex(self._axis.findData(preferred))
        except ValueError:
            pass
        form.addRow(self.tr("Surface plane"), self._axis)
        default = self._config.rebox_vacuum if self._config.remember_rebox else 15.0
        self._vacuum_spin = distance_spin(default)
        form.addRow(self.tr("Total vacuum"), self._vacuum_spin)
        panel.addLayout(form)
        self._join = QCheckBox(self.tr("Join layers split at the cell boundary"))
        self._normal = QCheckBox(self.tr("Make the adjusted vector perpendicular"))
        self._remember_check = QCheckBox(self.tr("Remember this value"))
        self._remember_check.setChecked(self._config.remember_rebox)
        for box in (self._join, self._normal, self._remember_check):
            panel.addWidget(box)
        self._warning = plain(wrap=True)
        self._warning.setProperty("hintKind", "warn")
        panel.addWidget(self._warning)
        panel.addStretch()
        self._summary = plain(wrap=True)
        panel.addWidget(self._summary)
        self._preview = CellPreview(self)
        body.addWidget(self._preview, 6)
        layout.addWidget(actions(self, self.tr("Cancel")))
        self._ok.setText(self.tr("Apply Vacuum"))
        self._axis.currentIndexChanged.connect(self._axis_changed)
        self._vacuum_spin.valueChanged.connect(self._refresh)
        self._join.toggled.connect(self._refresh)
        self._normal.toggled.connect(self._refresh)
        self._axis_changed()

    def _axis_changed(self):
        axis = self._axis.currentData()
        if axis is not None:
            self._join.blockSignals(True)
            self._join.setChecked(bool(self._model.atoms.pbc[axis]))
            self._join.setEnabled(bool(np.linalg.norm(self._model.cell[axis]) > 1e-9))
            self._join.blockSignals(False)
        self._refresh()

    def _refresh(self):
        axis = self._axis.currentData()
        source = self._model.atoms
        vacuum = self._vacuum_spin.value()
        self._candidate = None
        try:
            geom = film_geometry(source, axis, join=self._join.isChecked())
            self._candidate = rebox_slab(
                source, vacuum, axis=axis, join=self._join.isChecked(),
                perpendicular=self._normal.isChecked())
        except ValueError:
            self._ok.setEnabled(False)
            self._warning.setText(self.tr("Choose a cell with two independent in-plane vectors."))
            self._summary.clear()
            self._preview.update_structure(None)
            return
        self._ok.setEnabled(True)
        self._preview.update_structure(self._candidate, fixed=self._model.fixed_flags,
                                       bonds=self._model.bonds)
        if source.pbc.all() and not geom.prominent_gap:
            self._warning.setText(self.tr(
                "No clear vacuum gap on this axis. Check the surface plane. "
                "For a bulk crystal choose Cleave Surface."))
        elif not geom.height:
            self._warning.setText(self.tr("The missing third lattice vector will be created."))
        else:
            self._warning.clear()
        gap = f"{geom.gap:.2f} Å" if geom.height and geom.gap >= 0 else "—"
        self._summary.setText(self.tr(
            "Current gap    {}\nFilm thickness    {:.2f} Å\nNew normal height    {:.2f} Å\nVacuum per side    {:.2f} Å"
        ).format(gap, geom.thickness, geom.thickness + vacuum, vacuum * .5))

    def _on_accept(self):
        self._refresh()
        if self._candidate is None:
            return
        if self._model.has_disorder and QMessageBox.warning(
                self, self.tr("Mixed sites"),
                self.tr("The new cell will retain mixed-site occupancies. "
                        "Verify the surface plane before applying. Continue?"),
                QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Cancel) != QMessageBox.Yes:
            return
        self._config.rebox_vacuum = float(self._vacuum_spin.value())
        self._config.remember_rebox = self._remember_check.isChecked()
        self.result_atoms = self._candidate
        self.accept()
