"""KPOINTS editor panel and dialog.

Split into ``KpointsEditorPanel`` (embeddable widget, reused as the
KPOINTS tab of the unified input-file dialog) and ``KpointsEditorDialog``
(a thin QDialog shell that adds OK/Cancel and the save-file step; unknown
attribute lookups delegate to the panel).

Supports three modes:
- Automatic KSPACING (recommended)
- Manual k-mesh grid
- Line-mode for band structure
"""

from __future__ import annotations

import numpy as np

from PySide6.QtCore import QEvent, Qt
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QSlider,
    QSpinBox,
    QStackedWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from vaspen.ui.menu_button import MenuButton
from vaspen.utils.theme import input_font

from vaspen.core.vasp_input import (
    generate_kpoints_automatic,
    generate_kpoints_manual,
    generate_kpoints_line_mode,
    get_high_symmetry_points,
    KSPACING_RECOMMEND,
    estimate_k_mesh,
)


class KpointsEditorPanel(QWidget):
    """Embeddable KPOINTS editor (mode selector + parameters + preview)."""

    def __init__(self, structure_model=None, parent=None) -> None:
        super().__init__(parent)
        self._structure_model = structure_model
        #: Optional label → fractional coords override (e.g. a suggested
        #: pymatgen path); merged on top of the ASE special points.
        self._special_points_override: dict[str, np.ndarray] | None = None

        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        # ── Mode selector ──
        mode_row = QHBoxLayout()
        self._mode_label = QLabel(self.tr("KPOINTS Mode:"))
        mode_row.addWidget(self._mode_label)
        self._mode_combo = MenuButton()
        self._mode_combo.addItems([
            self.tr("Automatic (KSPACING) — recommended"),
            self.tr("Manual Mesh (n1 × n2 × n3)"),
            self.tr("Line-mode (Band Structure)"),
        ])
        self._mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        mode_row.addWidget(self._mode_combo, 1)
        layout.addLayout(mode_row)

        # ── Stacked parameter pages ──
        self._stack = QStackedWidget()
        self._stack.addWidget(self._build_automatic_page())
        self._stack.addWidget(self._build_manual_page())
        self._stack.addWidget(self._build_line_page())
        layout.addWidget(self._stack)

        # ── Estimated k-mesh info ──
        self._estimate_label = QLabel("")
        layout.addWidget(self._estimate_label)

        # ── Preview ──
        self._preview_label = QLabel(self.tr("Preview:"))
        layout.addWidget(self._preview_label)
        self._preview = QTextEdit()
        self._preview.setReadOnly(True)
        self._preview.setFont(input_font())
        self._preview.setMaximumHeight(180)
        layout.addWidget(self._preview)

        self._on_mode_changed(0)

    # ------------------------------------------------------------------
    # Language switching (embedded in the non-modal generate dialog)
    # ------------------------------------------------------------------

    def changeEvent(self, event: QEvent) -> None:
        if event.type() == QEvent.Type.LanguageChange:
            self._retranslate()
        super().changeEvent(event)

    def _retranslate(self) -> None:
        """Re-apply translatable texts; mode/values/preview text survive."""
        self._mode_label.setText(self.tr("KPOINTS Mode:"))
        mode = self._mode_combo.currentIndex()
        self._mode_combo.blockSignals(True)
        self._mode_combo.clear()
        self._mode_combo.addItems([
            self.tr("Automatic (KSPACING) — recommended"),
            self.tr("Manual Mesh (n1 × n2 × n3)"),
            self.tr("Line-mode (Band Structure)"),
        ])
        self._mode_combo.setCurrentIndex(mode)
        self._mode_combo.blockSignals(False)
        self._kspacing_label.setText(self.tr("KSPACING (2π/Å):"))
        self._kspacing_note.setText(
            self.tr("Recommended: Insulators = 0.04, Metals = 0.03")
            + "\n"
            + self.tr("Fine = 0.02, Coarse = 0.05")
        )
        for label, combo in ((self._scheme_auto_label, self._gamma_auto),
                             (self._scheme_manual_label, self._gamma_manual)):
            label.setText(self.tr("Scheme:"))
            index = combo.currentIndex()
            combo.blockSignals(True)
            combo.clear()
            combo.addItems([self.tr("Gamma-centered"), self.tr("Monkhorst-Pack")])
            combo.setCurrentIndex(index)
            combo.blockSignals(False)
        self._kmesh_label.setText(self.tr("k-mesh:"))
        self._kpath_label.setText(self.tr("k-path:"))
        self._band_path_edit.setToolTip(
            self.tr("High-symmetry k-path, e.g. G-X|X-W|W-L|L-G|G-K"))
        self._path_note.setText(
            self.tr("Format: <start>-<end>|<start>-<end>|...\n"
                    "Labels: G=Gamma, X, M, R, K, L, W, etc."))
        self._npoints_label.setText(self.tr("Points per segment:"))
        self._preview_label.setText(self.tr("Preview:"))
        # Re-render so the '#'-notes appear in the new language.
        self._update_estimate()
        self._update_preview()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def mode(self) -> str:
        """Current mode: "automatic" | "manual" | "line"."""
        return ["automatic", "manual", "line"][self._mode_combo.currentIndex()]

    def set_mode(self, mode: str) -> None:
        """Select a mode programmatically ("automatic"/"manual"/"line")."""
        index = {"automatic": 0, "manual": 1, "line": 2}[mode]
        self._mode_combo.setCurrentIndex(index)  # triggers _on_mode_changed

    def set_special_points_override(self, points: dict[str, np.ndarray] | None) -> None:
        """Override/extend the high-symmetry point table (or None to clear)."""
        self._special_points_override = points
        self._update_preview()

    def set_band_path_text(self, text: str) -> None:
        """Set the line-mode k-path text (e.g. "G-X|X-M|M-G")."""
        self._band_path_edit.setText(text)

    def load_content(self, text: str) -> tuple[str, str]:
        """Load an existing KPOINTS file into the controls.

        Returns ``(mode, note)`` — ``note`` is "" on a complete
        restoration, or a short explanation of what could not be
        recovered (the run editor shows it above the panel). Automatic
        (KSPACING) files load as the equivalent manual mesh: a mesh
        does not invert to a unique spacing, and editing the mesh is
        what "edit this file" means anyway.
        """
        lines = [ln.strip() for ln in text.splitlines()
                 if ln.strip() and not ln.strip().startswith("#")]
        note = ""
        if len(lines) < 3:
            self.set_mode("automatic")
            return "automatic", "unrecognized KPOINTS — loaded defaults"
        header, _count, mode_line = lines[0], lines[1], lines[2]
        low = mode_line.lower()
        if "line" in low:
            path = header.split(":", 1)[1].strip() if ":" in header \
                else "G-X|X-M|M-G"
            self._band_npoints.setValue(max(5, min(100, int(
                abs(float(_count)) / max(1, path.count("|") + 1)))))
            self.set_band_path_text(path)
            self.set_mode("line")
            return "line", note
        # mesh forms (Gamma / Monkhorst-Pack, explicit or KSPACING)
        try:
            mesh = [max(1, min(50, int(v)))
                    for v in lines[3].split()[:3]]
        except (ValueError, IndexError):
            mesh = [1, 1, 1]
        for spin, value in zip((self._k1_spin, self._k2_spin,
                                self._k3_spin), mesh):
            spin.setValue(value)
        gamma_index = 0 if "gamma" in low else 1
        self._gamma_manual.setCurrentIndex(gamma_index)
        self.set_mode("manual")
        if "kspacing" in header.lower():
            note = ("file was KSPACING-automatic — loaded as the "
                    "equivalent mesh")
        return "manual", note

    def content(self) -> str:
        """Validated KPOINTS text.

        Raises:
            ValueError: With a user-facing message when the preview is a
                '#'-prefixed error note (invalid input).
        """
        self._update_preview()
        text = self._preview.toPlainText()
        if text.startswith("#"):
            raise ValueError(text.lstrip("# ").strip())
        return text

    # ------------------------------------------------------------------
    # Page 1: Automatic KSPACING
    # ------------------------------------------------------------------

    def _build_automatic_page(self) -> QWidget:
        page = QWidget()
        form = QFormLayout(page)

        # KSPACING slider + numeric input (type any value with 0.001
        # precision; slider spans 0.001-0.100 — the useful range is
        # 0.01-0.08, with headroom on both ends)
        slider_row = QHBoxLayout()
        self._kspacing_slider = QSlider(Qt.Horizontal)
        self._kspacing_slider.setRange(1, 100)  # 0.001 to 0.100 (×1000)
        self._kspacing_slider.setValue(40)      # 0.040 default
        self._kspacing_slider.valueChanged.connect(self._on_kspacing_slider)
        slider_row.addWidget(self._kspacing_slider, 1)

        self._kspacing_spin = QDoubleSpinBox()
        self._kspacing_spin.setRange(0.001, 0.100)
        self._kspacing_spin.setDecimals(3)
        self._kspacing_spin.setSingleStep(0.001)
        self._kspacing_spin.setValue(0.040)
        self._kspacing_spin.setMinimumWidth(90)
        self._kspacing_spin.valueChanged.connect(self._on_kspacing_spin)
        slider_row.addWidget(self._kspacing_spin)
        self._kspacing_label = QLabel(self.tr("KSPACING (2π/Å):"))
        form.addRow(self._kspacing_label, slider_row)

        # Recommendation notes
        rec_text = (
            self.tr("Recommended: Insulators = 0.04, Metals = 0.03")
            + "\n"
            + self.tr("Fine = 0.02, Coarse = 0.05")
        )
        self._kspacing_note = QLabel(rec_text)
        self._kspacing_note.setWordWrap(True)
        form.addRow("", self._kspacing_note)

        # Gamma-centered checkbox
        self._gamma_auto = MenuButton()
        self._gamma_auto.addItems([self.tr("Gamma-centered"), self.tr("Monkhorst-Pack")])
        self._scheme_auto_label = QLabel(self.tr("Scheme:"))
        form.addRow(self._scheme_auto_label, self._gamma_auto)

        self._gamma_auto.currentIndexChanged.connect(self._update_preview)

        return page

    def _on_kspacing_slider(self, value: int) -> None:
        """Slider moved → sync the numeric input (blocked to avoid loops)."""
        self._kspacing_spin.blockSignals(True)
        self._kspacing_spin.setValue(value / 1000.0)
        self._kspacing_spin.blockSignals(False)
        self._update_estimate()
        self._update_preview()

    def _on_kspacing_spin(self, value: float) -> None:
        """Numeric input changed → sync the slider (blocked to avoid loops)."""
        self._kspacing_slider.blockSignals(True)
        self._kspacing_slider.setValue(round(value * 1000))
        self._kspacing_slider.blockSignals(False)
        self._update_estimate()
        self._update_preview()

    # ------------------------------------------------------------------
    # Page 2: Manual Mesh
    # ------------------------------------------------------------------

    def _build_manual_page(self) -> QWidget:
        page = QWidget()
        form = QFormLayout(page)

        mesh_row = QHBoxLayout()
        self._k1_spin = QSpinBox()
        self._k1_spin.setRange(1, 50)
        self._k1_spin.setValue(1)
        self._k2_spin = QSpinBox()
        self._k2_spin.setRange(1, 50)
        self._k2_spin.setValue(1)
        self._k3_spin = QSpinBox()
        self._k3_spin.setRange(1, 50)
        self._k3_spin.setValue(1)
        mesh_row.addWidget(QLabel("n1:"))
        mesh_row.addWidget(self._k1_spin)
        mesh_row.addWidget(QLabel("n2:"))
        mesh_row.addWidget(self._k2_spin)
        mesh_row.addWidget(QLabel("n3:"))
        mesh_row.addWidget(self._k3_spin)
        mesh_row.addStretch()
        self._kmesh_label = QLabel(self.tr("k-mesh:"))
        form.addRow(self._kmesh_label, mesh_row)

        self._gamma_manual = MenuButton()
        self._gamma_manual.addItems([self.tr("Gamma-centered"), self.tr("Monkhorst-Pack")])
        self._scheme_manual_label = QLabel(self.tr("Scheme:"))
        form.addRow(self._scheme_manual_label, self._gamma_manual)

        for spin in (self._k1_spin, self._k2_spin, self._k3_spin):
            spin.valueChanged.connect(self._update_preview)
        self._gamma_manual.currentIndexChanged.connect(self._update_preview)

        return page

    # ------------------------------------------------------------------
    # Page 3: Line-mode (Band)
    # ------------------------------------------------------------------

    def _build_line_page(self) -> QWidget:
        page = QWidget()
        form = QFormLayout(page)

        self._band_path_edit = QLineEdit("G-X|X-M|M-G")
        self._band_path_edit.setToolTip(
            self.tr("High-symmetry k-path, e.g. G-X|X-W|W-L|L-G|G-K")
        )
        self._band_path_edit.textChanged.connect(self._update_preview)
        self._kpath_label = QLabel(self.tr("k-path:"))
        form.addRow(self._kpath_label, self._band_path_edit)

        self._path_note = QLabel(
            self.tr("Format: <start>-<end>|<start>-<end>|...\n"
                    "Labels: G=Gamma, X, M, R, K, L, W, etc.")
        )
        self._path_note.setWordWrap(True)
        form.addRow("", self._path_note)

        self._band_npoints = QSpinBox()
        self._band_npoints.setRange(5, 100)
        self._band_npoints.setValue(20)
        self._band_npoints.valueChanged.connect(self._update_preview)
        self._npoints_label = QLabel(self.tr("Points per segment:"))
        form.addRow(self._npoints_label, self._band_npoints)

        return page

    # ------------------------------------------------------------------
    # Mode switching
    # ------------------------------------------------------------------

    def _on_mode_changed(self, index: int) -> None:
        self._stack.setCurrentIndex(index)
        self._update_estimate()
        self._update_preview()

    # ------------------------------------------------------------------
    # Estimate
    # ------------------------------------------------------------------

    def _periodic_cell(self) -> np.ndarray | None:
        """The model's cell when the structure is periodic, else None.

        A molecule (no cell, or a degenerate cell) has no meaningful
        k-points — the preview shows an explanatory note instead of
        fabricating a mesh for a fake unit cell.
        """
        if self._structure_model is None or self._structure_model.n_atoms == 0:
            return None
        cell = np.asarray(self._structure_model.cell, dtype=float)
        if cell.shape != (3, 3) or np.linalg.matrix_rank(cell) < 3:
            return None
        return cell

    def _update_estimate(self) -> None:
        cell = self._periodic_cell()
        if cell is None:
            self._estimate_label.setText("")
            return

        mode = self._mode_combo.currentIndex()
        if mode == 0:  # automatic
            spacing = self._kspacing_spin.value()
            try:
                mesh = estimate_k_mesh(cell, spacing)
                self._estimate_label.setText(
                    self.tr("Estimated mesh: {} × {} × {}").format(*mesh)
                )
            except Exception:
                self._estimate_label.setText("")
        else:
            self._estimate_label.setText("")

    # ------------------------------------------------------------------
    # Preview
    # ------------------------------------------------------------------

    def _update_preview(self) -> None:
        mode = self._mode_combo.currentIndex()

        if mode == 0:  # automatic
            spacing = self._kspacing_spin.value()
            gamma = self._gamma_auto.currentIndex() == 0
            cell = self._periodic_cell()
            if cell is None:
                content = self.tr(
                    "# The structure is not periodic — wrap it in a "
                    "periodic cell first.")
            else:
                content = generate_kpoints_automatic(
                    cell,
                    k_spacing=spacing,
                    gamma_centered=gamma,
                )
        elif mode == 1:  # manual
            k1 = self._k1_spin.value()
            k2 = self._k2_spin.value()
            k3 = self._k3_spin.value()
            gamma = self._gamma_manual.currentIndex() == 0
            content = generate_kpoints_manual(k1, k2, k3, gamma_centered=gamma)
        else:  # line mode
            raw = self._band_path_edit.text().strip()
            segments = []
            for seg in raw.split("|"):
                parts = seg.split("-")
                if len(parts) == 2:
                    segments.append((parts[0].strip(), parts[1].strip()))
            if not segments:
                segments = [("G", "X")]
            npts = self._band_npoints.value()
            content = self._line_mode_content(segments, npts)

        self._preview.setPlainText(content)

    def _line_mode_content(self, segments: list[tuple[str, str]], npts: int) -> str:
        """Line-mode KPOINTS preview, or a '#'-prefixed error note.

        '#'-prefixed content is intentionally invalid VASP input and is
        rejected by content() / _on_accept.
        """
        if self._structure_model is None or self._structure_model.n_atoms == 0:
            return self.tr("# Open a structure to compute the k-path coordinates.")
        special: dict[str, np.ndarray] = {}
        try:
            special.update(get_high_symmetry_points(self._structure_model.cell))
        except Exception:
            pass
        if self._special_points_override:
            special.update(self._special_points_override)
        if not special:
            return self.tr("# Cannot determine high-symmetry points for this cell.")
        try:
            return generate_kpoints_line_mode(segments, npts, special_points=special)
        except ValueError as e:
            return self.tr("# {}").format(e)


class KpointsEditorDialog(QDialog):
    """Dialog shell around KpointsEditorPanel (OK saves to file, Cancel)."""

    def __init__(self, structure_model=None, parent=None) -> None:
        super().__init__(parent)
        self._panel = KpointsEditorPanel(structure_model, self)

        self.setWindowTitle(self.tr("Generate KPOINTS"))
        self.resize(650, 500)
        layout = QVBoxLayout(self)
        layout.addWidget(self._panel)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def __getattr__(self, name: str):
        """Delegate unknown attributes to the embedded panel."""
        panel = self.__dict__.get("_panel")
        if panel is not None:
            try:
                return getattr(panel, name)
            except AttributeError:
                pass
        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute {name!r}")

    def _on_accept(self) -> None:
        panel = self._panel
        panel._update_preview()
        content = panel._preview.toPlainText()
        if content.startswith("#"):
            QMessageBox.warning(
                self,
                self.tr("Cannot Generate KPOINTS"),
                content.lstrip("# "),
            )
            return

        filepath, _ = QFileDialog.getSaveFileName(
            self,
            self.tr("Save KPOINTS"),
            "KPOINTS",
            "KPOINTS files (*);;All files (*)",
        )
        if filepath:
            from pathlib import Path
            Path(filepath).write_text(content, encoding="utf-8", newline="\n")
            self.accept()
