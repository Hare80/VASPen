"""Interactive, independent crystal viewer used by the two import dialogs."""

from __future__ import annotations

from collections import Counter

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (
    QCheckBox, QFormLayout, QFrame, QHBoxLayout, QLabel,
    QScrollArea, QSizePolicy, QStackedWidget, QToolButton, QVBoxLayout, QWidget,
)

from vaspen.core.render_settings import RenderSettings
from vaspen.core.structure_info import Inspection
from vaspen.ui.icons import bind_icon
from vaspen.ui.viewport3d import Viewport3D, element_color
from vaspen.utils import theme


def plain(text="", *, role="", wrap=False) -> QLabel:
    label = QLabel(text)
    label.setTextFormat(Qt.PlainText)
    label.setWordWrap(wrap)
    if role:
        label.setProperty("role", role)
    return label


def strong(label: QLabel, extra=0) -> QLabel:
    font = QFont(label.font())
    font.setWeight(QFont.DemiBold)
    font.setPointSizeF(max(9, font.pointSizeF()) + extra)
    label.setFont(font)
    return label


def chemical_text(formula: str) -> str:
    return formula.translate(str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉"))


def _color_dot(symbol: str) -> QIcon:
    image = QPixmap(28, 28)
    image.fill(Qt.transparent)
    p = QPainter(image)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(QColor(90, 110, 135))
    p.setBrush(QColor.fromRgbF(*element_color(symbol)))
    p.drawEllipse(3, 3, 22, 22)
    p.end()
    image.setDevicePixelRatio(2)
    return QIcon(image)


class StructurePreview(QStackedWidget):
    """Rotating or repeating this view never changes the imported coordinates."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._data: Inspection | None = None
        self.setMinimumWidth(495)
        self._placeholder = plain(role="muted", wrap=True)
        self._placeholder.setAlignment(Qt.AlignCenter)
        self._placeholder.setObjectName("libraryPlaceholder")
        self.addWidget(self._placeholder)

        panel = QWidget()
        outer = QVBoxLayout(panel)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(9)
        heading = QHBoxLayout()
        self._formula = strong(plain(), 8)
        self._formula.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self._formula.setMaximumWidth(300)
        heading.addWidget(self._formula)
        self._name = strong(plain(wrap=True), 2)
        self._name.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        heading.addWidget(self._name, 1)
        self._reference = plain(role="badge")
        self._reference.setTextInteractionFlags(Qt.TextSelectableByMouse)
        heading.addWidget(self._reference)
        outer.addLayout(heading)

        body = QHBoxLayout()
        body.setSpacing(10)
        scene = QFrame()
        scene.setObjectName("libraryCard")
        scene_box = QVBoxLayout(scene)
        scene_box.setSpacing(6)
        scene_box.setContentsMargins(8, 7, 8, 7)
        self._viewport = Viewport3D()
        self._viewport.setMinimumSize(233, 190)
        self._viewport.set_render_settings(theme.sync_background_for_theme(
            RenderSettings.default(), theme.current_theme()))
        self._viewport.setToolTip(self.tr("Drag to rotate · wheel to zoom · right-drag to pan"))
        scene_box.addWidget(self._viewport, 1)
        self._legend = QHBoxLayout()
        self._legend.setSpacing(9)
        scene_box.addLayout(self._legend)
        buttons = QHBoxLayout()
        self._repeat = QCheckBox()
        self._repeat.setToolTip(self.tr(
            "Repeat periodic directions for display only. Imports keep the original cell."))
        self._repeat.toggled.connect(self._draw)
        buttons.addWidget(self._repeat)
        buttons.addStretch()
        self._cell = QToolButton()
        self._cell.setCheckable(True)
        self._cell.setChecked(True)
        self._cell.setToolTip(self.tr("Show unit cell"))
        bind_icon(self._cell, "cell")
        self._cell.toggled.connect(self._viewport.set_show_cell)
        buttons.addWidget(self._cell)
        reset = QToolButton()
        reset.setToolTip(self.tr("Fit and reset view"))
        bind_icon(reset, "fit")
        reset.clicked.connect(self._reset)
        buttons.addWidget(reset)
        scene_box.addLayout(buttons)
        body.addWidget(scene, 1)

        details = QFrame()
        details.setObjectName("libraryCard")
        self._form = QFormLayout(details)
        self._form.setContentsMargins(12, 11, 12, 11)
        self._form.setVerticalSpacing(8)
        self._form.setHorizontalSpacing(10)
        self._form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFixedWidth(245)
        scroll.setWidget(details)
        body.addWidget(scroll)
        outer.addLayout(body, 1)
        self.addWidget(panel)

    def clear(self, text: str):
        self._data = None
        self._placeholder.setText(text)
        self.setCurrentIndex(0)
        self._viewport.set_structure(None)

    def _field(self, label: str, value: str, hint: str = ""):
        name = plain(label, role="muted")
        text = plain(value, wrap=True)
        text.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        text.setTextInteractionFlags(Qt.TextSelectableByMouse)
        text.setToolTip(hint or value)
        name.setToolTip(hint or label)
        self._form.addRow(name, text)

    def _system(self, number: int) -> str:
        return next(name for limit, name in [
            (2, self.tr("Triclinic")), (15, self.tr("Monoclinic")),
            (74, self.tr("Orthorhombic")), (142, self.tr("Tetragonal")),
            (167, self.tr("Trigonal")), (194, self.tr("Hexagonal")),
            (230, self.tr("Cubic"))] if number <= limit)

    def display(self, data: Inspection, *, formula: str, name: str, source: str,
                remote_symmetry: bool = False, extra=()) -> None:
        self._data = data
        atoms = data.atoms
        self._formula.setText(chemical_text(formula))
        self._formula.setToolTip(formula)
        self._name.setText(name)
        self._reference.setText(source)
        self._reference.setToolTip(source)
        while self._form.rowCount():
            self._form.removeRow(0)
        self._form.addRow(strong(plain(self.tr("Structure")), 1))
        self._field(self.tr("Sites"), str(len(atoms)))
        if data.number:
            self._field(self.tr("Crystal system"), self._system(data.number))
            origin = self.tr("Reported by MP") if remote_symmetry else self.tr(
                "Local spglib calculation · tolerance 0.01 Å")
            self._field(self.tr("Space group") if remote_symmetry else self.tr("Local group"),
                        f"{data.group}  ·  {data.number}", origin)
        else:
            dimensions = int(atoms.pbc.sum())
            self._field(self.tr("Periodicity"),
                        f"{dimensions}D" if dimensions else self.tr("Molecule"))
        if data.disordered:
            self._field(self.tr("Occupancy"), self.tr("Mixed sites"))
        if data.density:
            self._field(self.tr("Cell density"), f"{data.density:.3f} g/cm³")
        if data.volume:
            self._field(self.tr("Volume"), f"{data.volume:.2f} Å³")
        if data.lattice:
            self._form.addRow(strong(plain(self.tr("Lattice")), 1))
            for key, value in zip("abc", data.lattice[:3]):
                self._field(key, f"{value:.4f} Å")
            self._field("α / β / γ", "  ".join(f"{v:.1f}°" for v in data.lattice[3:]))
        if extra:
            self._form.addRow(strong(plain(self.tr("MP properties")), 1))
            for key, value in extra:
                self._field(key, value)
        self._set_legend(Counter(atoms.get_chemical_symbols()))
        repeats = tuple(2 if b else 1 for b in atoms.pbc)
        self._repeat.setVisible(bool(atoms.pbc.any()) and len(atoms) * int(np.prod(repeats)) <= 512)
        self._repeat.setText(self.tr("View {}").format(" × ".join(map(str, repeats))))
        self._repeat.blockSignals(True)
        self._repeat.setChecked(not self._repeat.isHidden() and len(atoms) <= 3)
        self._repeat.blockSignals(False)
        self._cell.setVisible(bool(atoms.pbc.any()))
        self.setCurrentIndex(1)
        self._draw()

    def _set_legend(self, counts):
        while self._legend.count():
            item = self._legend.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self._legend.addStretch()
        for index, (symbol, n) in enumerate(counts.items()):
            if index == 5:
                rest = plain(f"+{len(counts) - index}")
                rest.setToolTip(" · ".join(f"{k} × {v}" for k, v in counts.items()))
                self._legend.addWidget(rest)
                break
            dot = plain()
            dot.setPixmap(_color_dot(symbol).pixmap(14))
            self._legend.addWidget(dot)
            self._legend.addWidget(plain(f"{symbol} × {n}"))
        self._legend.addStretch()

    def _draw(self) -> None:
        if self._data is None:
            return
        atoms = self._data.atoms
        bonds = self._data.bonds
        flags = self._data.fixed
        if self._repeat.isChecked():
            count = tuple(2 if b else 1 for b in atoms.pbc)
            atoms = atoms.copy()
            atoms.set_constraint()
            atoms = atoms.repeat(count)
            bonds = None
            if flags is not None:
                flags = np.tile(flags, (int(np.prod(count)), 1))
        if flags is None:
            flags = np.zeros((len(atoms), 3), dtype=bool)
        self._viewport.set_structure(atoms, bonds=bonds, fixed=flags)
        self._reset()

    def _reset(self):
        self._viewport.fit_preview()
