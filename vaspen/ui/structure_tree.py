"""Structure tree — atom list + cell parameters panel (left dock).

Shows cell parameters and an editable atom table. Selection is synced
both ways with the StructureModel / 3D viewport: clicking a row selects
the atom (and highlights it in 3D), and selecting in 3D highlights the
row here. Positions are editable by double-click; atoms can be added or
deleted via the context menu.
"""

from __future__ import annotations

import math

import numpy as np
from ase.data import chemical_symbols

from PySide6.QtCore import (
    QAbstractTableModel, QEvent, QItemSelection, QItemSelectionModel, QModelIndex, Qt,
)
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCompleter,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QStyledItemDelegate,
    QTableView,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from vaspen.core.builder import StructureBuilder
from vaspen.core.structure import StructureModel
from vaspen.ui.viewport3d import element_text_color
from vaspen.utils.theme import is_dark


def composition_text(
    comp: list[tuple[str, float]],
    n_sites: int,
    translate,
) -> str:
    """MS-style composition line: ``"Fe 65.0% · Ni 25.0% · Vacancy 10.0%"``.

    Shared by the structure tree (overall composition) and the atom
    properties panel (single-site composition).

    Args:
        comp: (symbol, total occupancy) pairs, sorted.
        n_sites: Number of sites/atoms the totals are over.
        translate: Callable resolving "Vacancy" in the UI language.
    """
    parts = [f"{sym} {occ / n_sites * 100:.1f}%" for sym, occ in comp]
    vacancy = n_sites - sum(occ for _, occ in comp)
    if vacancy > 1e-9:
        parts.append(f"{translate('Vacancy')} {vacancy / n_sites * 100:.1f}%")
    return " · ".join(parts)


class _ElementDelegate(QStyledItemDelegate):
    """Inline editor for the Element column with symbol autocomplete."""

    def createEditor(self, parent, option, index):
        editor = QLineEdit(parent)
        completer = QCompleter(
            [s for s in chemical_symbols if s != "X"], editor)
        completer.setCaseSensitivity(Qt.CaseInsensitive)
        completer.setFilterMode(Qt.MatchContains)
        editor.setCompleter(completer)
        return editor


class _CoordinateDelegate(QStyledItemDelegate):
    """Trim insignificant zeros for display only. Keep six digits in the editor."""

    def displayText(self, value, locale):
        text = str(value)
        if "." in text:
            text = text.rstrip("0").rstrip(".")
        return "0" if text == "-0" else text


class _AtomTable(QAbstractTableModel):
    """Expose array snapshots to Qt. Only visible cells need formatting."""

    def __init__(self, panel):
        super().__init__(panel)
        self._headers = []
        self._symbols = []
        self._values = np.empty((0, 3))
        self._frozen = np.empty(0, dtype=bool)
        self._colors = {}

    def update_rows(self, model: StructureModel, headers: list[str], fractional: bool):
        reset = len(self._symbols) != model.n_atoms
        if reset:
            self.beginResetModel()
        changed_headers = self._headers != headers
        self._headers = headers
        self._symbols = model.symbols
        self._values = model.scaled_positions if fractional else model.positions
        self._frozen = model.fixed_flags.any(axis=1)
        self._colors = {}
        for symbol in set(self._symbols):
            rgb = element_text_color(symbol, dark=is_dark())
            self._colors[symbol] = QColor(*(int(c * 255) for c in rgb[:3]))
        if reset:
            self.endResetModel()
        else:
            if changed_headers:
                self.headerDataChanged.emit(Qt.Horizontal, 0, 4)
            if self._symbols:
                self.dataChanged.emit(self.index(0, 0), self.index(len(self._symbols) - 1, 4))

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self._symbols)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else 5

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role == Qt.DisplayRole and orientation == Qt.Horizontal and 0 <= section < len(self._headers):
            return self._headers[section]
        return None

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid() or index.row() >= len(self._symbols):
            return None
        col, row = index.column(), index.row()
        if role == Qt.ForegroundRole and col == 1:
            return self._colors[self._symbols[row]]
        if role not in (Qt.DisplayRole, Qt.EditRole, Qt.ToolTipRole):
            return None
        if col == 0:
            return str(row + 1)
        if col == 1:
            return self._symbols[row]
        return f"{self._values[row, col - 2]:.6f}"

    def flags(self, index):
        if not index.isValid() or index.row() >= len(self._symbols):
            return Qt.NoItemFlags
        flags = Qt.ItemIsEnabled | Qt.ItemIsSelectable
        if index.column() == 1 or (index.column() >= 2 and not self._frozen[index.row()]):
            flags |= Qt.ItemIsEditable
        return flags

    def setData(self, index, value, role=Qt.EditRole):
        if role != Qt.EditRole or not self.flags(index) & Qt.ItemIsEditable:
            return False
        if str(value) == self.data(index, Qt.EditRole):
            return True
        return self.parent()._apply_edit(index.row(), index.column(), str(value))


class StructureTreePanel(QWidget):
    """Left-dock panel: cell parameters + atom table."""

    def __init__(self, model: StructureModel, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._model = model
        self._refreshing = False  # guards feedback loops during refresh
        self._frac_mode = False   # False = Cartesian, True = fractional

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)

        # ── Cell parameters ──
        self._cell_label = QLabel(self.tr("No structure loaded."))
        self._cell_label.setWordWrap(True)
        layout.addWidget(self._cell_label)

        # ── Cartesian / fractional toggle (periodic structures only).
        # The label shows the CURRENT mode; clicking switches — no
        # checked/highlighted state (user preference). ──
        self._frac_btn = QToolButton(self)
        self._frac_btn.setText(self.tr("Cartesian"))
        self._frac_btn.setToolTip(
            self.tr("Click to switch between Cartesian and fractional coordinates"))
        self._frac_btn.clicked.connect(self._on_frac_clicked)
        layout.addWidget(self._frac_btn)

        # ── Atom table ──
        self._table = QTableView()
        self._rows = _AtomTable(self)
        self._table.setModel(self._rows)
        header = self._table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Stretch)
        for col in (0, 1):
            header.setSectionResizeMode(col, QHeaderView.Fixed)
        self._table.setObjectName("atomTable")
        self._table.verticalHeader().setDefaultSectionSize(25)
        self._table.verticalHeader().setVisible(False)
        self._table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self._table.setEditTriggers(
            QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed
        )
        self._table.setContextMenuPolicy(Qt.CustomContextMenu)
        self._table.customContextMenuRequested.connect(self._on_context_menu)
        # Element column: inline editor with symbol autocomplete.
        self._table.setItemDelegateForColumn(1, _ElementDelegate(self._table))
        for col in (2, 3, 4):
            self._table.setItemDelegateForColumn(col, _CoordinateDelegate(self._table))
        self._table.selectionModel().selectionChanged.connect(self._on_selection_changed)
        layout.addWidget(self._table, 1)

        self.set_model(model)

    # ------------------------------------------------------------------
    # Model wiring
    # ------------------------------------------------------------------

    def set_model(self, model: StructureModel) -> None:
        """Connect to a new StructureModel (models are replaced on New)."""
        if self._model is not None and self._model is not model:
            try:
                self._model.structure_loaded.disconnect(self.refresh)
                self._model.structure_modified.disconnect(self.refresh)
                self._model.atom_selected.disconnect(self._on_model_selection)
                self._model.selection_cleared.disconnect(self._on_selection_cleared)
                self._model.selection_changed.disconnect(self._on_model_selection_changed)
            except (TypeError, RuntimeError):
                pass  # not connected to this model
        self._model = model
        model.structure_loaded.connect(self.refresh)
        model.structure_modified.connect(self.refresh)
        model.atom_selected.connect(self._on_model_selection)
        model.selection_cleared.connect(self._on_selection_cleared)
        model.selection_changed.connect(self._on_model_selection_changed)
        self.refresh()

    # ------------------------------------------------------------------
    # Refresh
    # ------------------------------------------------------------------

    def changeEvent(self, event: QEvent) -> None:
        """Re-apply translatable texts when the language changes."""
        if event.type() == QEvent.Type.LanguageChange:
            self.refresh()
        super().changeEvent(event)

    def refresh(self) -> None:
        """Rebuild the cell label and atom table from the model."""
        model = self._model
        self._refreshing = True
        try:
            periodic = model.is_periodic
            self._frac_btn.setEnabled(periodic and model.n_atoms > 0)
            frac_mode = self._frac_mode and periodic
            if self._frac_mode and not periodic:
                self._frac_mode = False  # model became a molecule
            # The label shows the CURRENT coordinate mode.
            self._frac_btn.setText(
                self.tr("Fractional") if self._frac_mode else self.tr("Cartesian"))

            headers = [self.tr("Index"), self.tr("Element")]
            headers.extend(["fx", "fy", "fz"] if frac_mode else ["x (Å)", "y (Å)", "z (Å)"])
            metrics = self._table.fontMetrics()
            for col, value in enumerate((str(model.n_atoms), "Mg")):
                width = max(metrics.horizontalAdvance(s) for s in (headers[col], value))
                self._table.setColumnWidth(col, width + 12)

            # Cell parameters
            if model.n_atoms == 0:
                self._cell_label.setText(self.tr("No structure loaded."))
            else:
                a, b, c = model.cell_lengths
                alpha, beta, gamma = model.cell_angles
                text = self.tr(
                    "Formula: {}\na = {:.3f} Å   b = {:.3f} Å   c = {:.3f} Å\n"
                    "α = {:.2f}°   β = {:.2f}°   γ = {:.2f}°").format(
                        model.chemical_formula, a, b, c, alpha, beta, gamma
                    )
                if model.has_disorder:
                    # MS-style composition line (element percentages)
                    text += "\n" + self.tr("Composition: {}").format(
                        composition_text(model.composition(), model.n_atoms,
                                         self.tr))
                self._cell_label.setText(text)

            self._rows.update_rows(model, headers, frac_mode)
            self._select_rows(model.selected_indices)
        finally:
            self._refreshing = False

    def _on_frac_clicked(self) -> None:
        """Cartesian ↔ fractional coordinate display/edit mode."""
        self._frac_mode = not self._frac_mode
        self.refresh()

    # ------------------------------------------------------------------
    # Selection sync (table → model)
    # ------------------------------------------------------------------

    def _on_selection_changed(self) -> None:
        if self._refreshing:
            return
        rows = {i.row() for i in self._table.selectionModel().selectedRows()}
        rows = {r for r in rows if 0 <= r < self._model.n_atoms}
        if rows != self._model.selected_indices:
            self._model.set_selection(rows)

    def _on_model_selection(self, index: int) -> None:
        if not self._refreshing and 0 <= index < self._rows.rowCount():
            if self._table.currentIndex().row() != index:
                self._refreshing = True
                try:
                    self._table.selectRow(index)
                finally:
                    self._refreshing = False

    def _select_rows(self, rows) -> None:
        """Replace the table selection with the given rows (one operation —
        calling selectRow() repeatedly would replace the selection each
        time, keeping only the last row in ExtendedSelection mode).

        The selection spans every column: selectedRows() only reports
        rows whose cells are ALL selected, and a programmatic select
        does not get the SelectRows expansion that mouse clicks do.
        """
        selection = QItemSelection()
        # One range for a contiguous selection, even for a large supercell.
        start = previous = None
        for row in sorted(rows):
            if not 0 <= row < self._rows.rowCount():
                continue
            if start is None:
                start = row
            elif row != previous + 1:
                selection.select(self._rows.index(start, 0), self._rows.index(previous, 4))
                start = row
            previous = row
        if start is not None:
            selection.select(self._rows.index(start, 0), self._rows.index(previous, 4))
        self._table.selectionModel().select(
            selection, QItemSelectionModel.ClearAndSelect)

    def _on_model_selection_changed(self) -> None:
        """Multi-select sync: mirror the model's selection set in the table."""
        if self._refreshing:
            return
        sel = self._model.selected_indices
        rows = {i.row() for i in self._table.selectionModel().selectedRows()}
        if rows == sel:
            return
        self._refreshing = True
        try:
            self._select_rows(sel)
        finally:
            self._refreshing = False

    def _on_selection_cleared(self) -> None:
        if not self._refreshing:
            self._refreshing = True
            try:
                self._table.clearSelection()
            finally:
                self._refreshing = False

    # ------------------------------------------------------------------
    # Editing
    # ------------------------------------------------------------------

    def _apply_edit(self, row: int, col: int, text: str) -> bool:
        """The structure model owns validation, undo and refresh notifications."""
        if self._refreshing:
            return False
        if col == 1:
            symbol = text.strip().capitalize()
            if symbol not in chemical_symbols:
                QMessageBox.warning(
                    self, self.tr("Invalid Element"),
                    self.tr("Unknown element: {}").format(text))
                return False
            try:
                StructureBuilder.replace_element(self._model, row, symbol)
            except (ValueError, TypeError, IndexError) as exc:
                QMessageBox.warning(self, self.tr("Invalid Element"), str(exc))
                return False
            return True
        try:
            number = float(text)
            if not math.isfinite(number):
                raise ValueError
        except ValueError:
            QMessageBox.warning(
                self, self.tr("Invalid Position"),
                self.tr("Position must be a number."))
            return False
        position = self._rows._values[row].copy()
        position[col - 2] = number
        try:
            if self._frac_mode and self._model.is_periodic:
                self._model.set_atom_scaled_position(row, position)
            else:
                self._model.set_atom_position(row, position)
        except ValueError as exc:
            QMessageBox.warning(self, self.tr("Frozen Atom"), str(exc))
            return False
        return True

    def _on_context_menu(self, pos) -> None:
        row = self._table.rowAt(pos.y())
        menu = QMenu(self)

        add_action = menu.addAction(self.tr("Add Atom..."))
        delete_action = menu.addAction(self.tr("Delete Atom"))
        delete_action.setEnabled(0 <= row < self._model.n_atoms)

        chosen = menu.exec(self._table.mapToGlobal(pos))
        if chosen is add_action:
            self._add_atom()
        elif chosen is delete_action:
            self._model.delete_atom(row)

    def _add_atom(self) -> None:
        """Prompt for 'Element x y z' and append the atom."""
        text, ok = QInputDialog.getText(
            self,
            self.tr("Add Atom"),
            self.tr("Element and Cartesian position (x y z), e.g. Fe 1.0 2.0 3.0:"),
        )
        if not ok or not text.strip():
            return
        parts = text.split()
        if len(parts) != 4:
            QMessageBox.warning(
                self,
                self.tr("Invalid Input"),
                self.tr("Expected format: Element x y z"),
            )
            return
        try:
            symbol = parts[0].capitalize()
            position = np.array([float(x) for x in parts[1:4]])
            StructureBuilder.add_atom(self._model, symbol, position)
        except (ValueError, TypeError) as e:
            QMessageBox.warning(self, self.tr("Invalid Input"), str(e))
