"""Shared, independent OpenGL view for cell operations."""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QDialogButtonBox, QDoubleSpinBox, QFrame, QHBoxLayout,
    QToolButton, QVBoxLayout,
)

from vaspen.core.render_settings import RenderSettings
from vaspen.ui.icons import bind_icon
from vaspen.ui.structure_preview import plain, strong
from vaspen.ui.viewport3d import Viewport3D
from vaspen.utils import theme


def distance_spin(value: float, *, low=.5, high=100.0, decimals=2) -> QDoubleSpinBox:
    spin = QDoubleSpinBox()
    spin.setDecimals(decimals)
    spin.setRange(low, high)
    spin.setSingleStep(.5)
    spin.setValue(float(value))
    spin.setSuffix(" Å")
    spin.setKeyboardTracking(False)
    return spin


def actions(dialog, cancel_text):
    controls = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    controls.button(QDialogButtonBox.Cancel).setText(cancel_text)
    controls.accepted.connect(dialog._on_accept)
    controls.rejected.connect(dialog.reject)
    dialog._ok = controls.button(QDialogButtonBox.Ok)
    dialog._ok.setObjectName("runLocal")
    bind_icon(dialog._ok, "check", "inverse")
    return controls


class CellPreview(QFrame):
    """Render only the latest geometry, keeping model edits out of the preview."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("libraryCard")
        self.setMinimumSize(292, 320)
        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        self._label = strong(plain(self.tr("Preview")), 1)
        row.addWidget(self._label)
        row.addStretch()
        reset = QToolButton()
        reset.setToolTip(self.tr("Fit and reset view"))
        bind_icon(reset, "fit")
        row.addWidget(reset)
        layout.addLayout(row)
        self.viewport = Viewport3D()
        self.viewport.set_render_settings(theme.sync_background_for_theme(
            RenderSettings.default(), theme.current_theme()))
        self.viewport.set_show_cell(True)
        reset.clicked.connect(self.viewport.fit_preview)
        layout.addWidget(self.viewport, 1)
        prompt = plain(self.tr("Drag to rotate · scroll to zoom"), role="muted")
        prompt.setAlignment(Qt.AlignCenter)
        layout.addWidget(prompt)
        self._pending = None
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._draw)
        self._first = True

    def update_structure(self, atoms, *, fixed=None, bonds=None):
        self._pending = (atoms, fixed, bonds)
        self._timer.start(40)

    def _draw(self):
        atoms, fixed, bonds = self._pending
        self.viewport.set_structure(atoms, bonds=bonds, fixed=fixed, reset_view=self._first)
        if atoms is not None:
            self.viewport.fit_preview(keep_direction=not self._first)
            self._first = False
        else:
            self._first = True
