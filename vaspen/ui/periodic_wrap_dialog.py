"""Molecule vacuum box with a live, non-destructive preview."""

from __future__ import annotations

import numpy as np
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QFormLayout, QHBoxLayout, QVBoxLayout,
    QWidget,
)

from vaspen.core.cell_geometry import molecule_box
from vaspen.ui.cell_preview import CellPreview, actions, distance_spin
from vaspen.ui.structure_preview import plain, strong
from vaspen.utils.config import AppConfig


class PeriodicWrapDialog(QDialog):
    """Padding is per face. A custom box is useful for matching NEB cells."""

    def __init__(self, parent=None, *, atoms=None):
        super().__init__(parent)
        self._config = AppConfig()
        self.atoms = atoms
        self.result_atoms = None
        self.padding = 5.0
        self.setWindowTitle(self.tr("Molecule in a Box"))
        self.setModal(True)
        self.resize(830, 490)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        row = QHBoxLayout()
        row.setSpacing(16)
        layout.addLayout(row, 1)
        left = QWidget()
        left.setMaximumWidth(355)
        panel = QVBoxLayout(left)
        panel.setContentsMargins(0, 0, 0, 0)
        panel.setSpacing(12)
        panel.addWidget(strong(plain(self.tr("Molecule in a Box")), 5))
        panel.addWidget(plain(self.tr(
            "Center the molecule in a periodic cell. Bond lengths and angles stay the same."),
            role="muted", wrap=True))
        form = QFormLayout()
        self._shape = QComboBox()
        self._shape.addItems([self.tr("Orthorhombic"), self.tr("Cubic"), self.tr("Custom lengths")])
        form.addRow(self.tr("Box shape"), self._shape)
        default = self._config.wrap_padding if self._config.remember_wrap_padding else 5.0
        self._padding_spin = distance_spin(default, high=50.)
        form.addRow(self.tr("Vacuum per side"), self._padding_spin)
        self._lengths = [distance_spin(10., low=.01, high=10000., decimals=3) for _ in range(3)]
        for axis, spin in zip("abc", self._lengths):
            form.addRow(axis, spin)
        self._form = form
        panel.addLayout(form)
        self._remember_check = QCheckBox(self.tr("Remember this value"))
        self._remember_check.setChecked(self._config.remember_wrap_padding)
        panel.addWidget(self._remember_check)
        panel.addStretch()
        self._info = plain(wrap=True)
        panel.addWidget(self._info)
        row.addWidget(left, 4)
        self._preview = CellPreview(self)
        self._preview.setVisible(atoms is not None)
        row.addWidget(self._preview, 6)
        layout.addWidget(actions(self, self.tr("Cancel")))
        self._ok.setText(self.tr("Create Box"))
        self._shape.currentIndexChanged.connect(self._refresh)
        for spin in (self._padding_spin, *self._lengths):
            spin.valueChanged.connect(self._refresh)
        self._custom_initialized = False
        self._refresh()

    def _refresh(self):
        custom = self._shape.currentIndex() == 2
        self._form.setRowVisible(self._padding_spin, not custom)
        self._remember_check.setVisible(not custom)
        for spin in self._lengths:
            self._form.setRowVisible(spin, custom)
        if self.atoms is None:
            return
        if custom and not self._custom_initialized and self.result_atoms is not None:
            self._custom_initialized = True
            for spin, length in zip(self._lengths, self.result_atoms.cell.lengths()):
                spin.blockSignals(True)
                spin.setValue(float(length))
                spin.blockSignals(False)
        self.result_atoms = None
        try:
            self.result_atoms = molecule_box(
                self.atoms, self._padding_spin.value(), cubic=self._shape.currentIndex() == 1,
                lengths=[spin.value() for spin in self._lengths] if custom else None)
        except ValueError:
            self._ok.setEnabled(False)
            self._preview.update_structure(None)
            self._info.setText(self.tr("Increase each length beyond the molecular span."))
            return
        size = self.result_atoms.cell.lengths()
        gap = size - np.ptp(self.result_atoms.positions, axis=0)
        numbers = lambda values: " × ".join(f"{x:.3f}" for x in values) + " Å"
        self._info.setText(self.tr("Cell lengths\n{}\n\nGap between copies (x, y, z)\n{}").format(
            numbers(size), numbers(gap)))
        self._preview.update_structure(self.result_atoms)
        self._ok.setEnabled(True)

    def _on_accept(self):
        self._refresh()
        if self.atoms is not None and self.result_atoms is None:
            return
        self.padding = float(self._padding_spin.value())
        if self._shape.currentIndex() != 2:
            self._config.wrap_padding = self.padding
            self._config.remember_wrap_padding = self._remember_check.isChecked()
        self.accept()
