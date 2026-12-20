"""Surface / slab cutting dialog with live preview in the 3D viewport.

Non-modal and persistent while open, so it implements changeEvent +
_retranslate (DEVELOPMENT.md §11.2 pattern). Every parameter change renders
the selected slab from a cached SlabInfo list into the viewport (the
model is untouched); Accept exposes the slab as result_structure,
Cancel/Esc restores the viewport to the model state.
"""

from __future__ import annotations

from ase import Atoms
from PySide6.QtCore import (
    QEvent,
    QObject,
    QRunnable,
    Qt,
    QThreadPool,
    QTimer,
    Signal,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from vaspen.core.cell_geometry import needs_bulk_reference, suggested_film
from vaspen.core.file_io import FileIO, extract_occupancy
from vaspen.core.structure import StructureModel
from vaspen.core.surface import (
    SlabInfo,
    _ComputeOrder,
    _subscript_formula,
    iter_slabs,
    slab_count,
    supercell_in_plane,
)
from vaspen.ui.menu_button import MenuButton
from vaspen.ui.icons import bind_icon
from vaspen.ui.tools import confirm_disorder_loss


class _SlabResultHolder(QObject):
    """Main-thread relay for pool results (auto-connection → queued).

    Three explicit signals, all carrying the generation for staleness
    checks — the dialog builds the termination list progressively:
    ``total`` announces the list size (instant — no slab built yet),
    ``item`` delivers one computed termination in its canonical slot,
    ``done`` closes the computation (or reports the error).
    """

    total = Signal(int, int)        # generation, count (-1 = unknown)
    item = Signal(int, int, object)  # generation, index, SlabInfo
    done = Signal(int, object, object)  # generation, error|None, key


class _SlabTask(QRunnable):
    """One slab computation on the global thread pool.

    QThreadPool manages the threads — unlike a hand-rolled QThread with
    deleteLater/quit, there is no thread-lifecycle race (the pattern
    crashed intermittently when queued signals were delivered during
    processEvents). The task is a dumb sequential loop: it reads the
    shared compute-order hint once per item (cooperative, GIL-atomic)
    and never touches UI state.
    """

    def __init__(self, holder: _SlabResultHolder, atoms: Atoms,
                 key: tuple, generation: int,
                 order: _ComputeOrder, *, confirmed_bulk=False) -> None:
        super().__init__()
        self._holder = holder
        self._atoms = atoms
        self._key = key
        self._generation = generation
        self._order = order
        self._options = {"confirmed_bulk": True} if confirmed_bulk else {}

    def run(self) -> None:
        if not self._notify(self._holder.total, self._generation,
                            self._total_hint()):
            return
        try:
            for index, info in iter_slabs(self._atoms, *self._key,
                                          order=self._order, **self._options):
                if not self._notify(self._holder.item, self._generation,
                                    index, info):
                    return
            self._notify(self._holder.done, self._generation, None, self._key)
        except Exception as e:  # noqa: BLE001 — surfaced in the dialog
            self._notify(self._holder.done, self._generation, e, self._key)

    def _total_hint(self) -> int:
        try:
            total = slab_count(self._atoms, *self._key, **self._options)
            return total if total is not None else -1
        except Exception:  # noqa: BLE001 — unknown pymatgen internals
            return -1

    @staticmethod
    def _notify(signal, *args) -> bool:
        """Emit a signal, or return False when the holder was destroyed
        while the task was running (defensive — nothing left to
        notify)."""
        try:
            signal.emit(*args)
            return True
        except RuntimeError:
            return False


class SurfaceDialog(QDialog):
    """Cleave a surface/slab from a bulk structure with live preview.

    The main viewport shows the cut slab while the dialog is open and
    stays rotatable/zoomable; MainWindow disables structure-editing
    entry points while the dialog lives (see _set_surface_editing_enabled).
    """

    rebox_requested = Signal()

    def __init__(
        self,
        structure_model: StructureModel,
        viewport,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._model = structure_model
        self._viewport = viewport
        self._bulk = self._model.bulk_reference
        self._review = self._bulk is not None
        if not self._review and len(self._model.atoms):
            try:
                self._review = needs_bulk_reference(self._model.atoms)
            except ValueError:
                self._review = True
        if not self._review:
            self._bulk = self._model.atoms
        self.result_structure: StructureModel | None = None
        # Single source of truth: one fixed-length slot per canonical
        # termination (None = computing). The dropdown is always a
        # rebuild of this array — idempotent, index-restoring.
        self._slab_infos: list[SlabInfo | None] = []
        self._cache_key: tuple[tuple[int, int, int], int, float] | None = None
        self._debounce: QTimer | None = None
        self._hint_state: str | None = None
        self._hint_detail = ""
        # Async computation on the global thread pool: a generation
        # counter guards against out-of-order results. Parameter changes
        # cancel the running task cooperatively (shared order hint,
        # main thread writes / worker reads — GIL-atomic) and start the
        # new computation immediately — the user never waits for the
        # old termination list to finish. The shared hint also lets a
        # click on an unloaded item jump the queue.
        self._generation = 0
        self._busy = False
        self._order = _ComputeOrder()
        self._result_holder = _SlabResultHolder()
        self._result_holder.total.connect(self._on_slabs_total)
        self._result_holder.item.connect(self._on_slab_item)
        self._result_holder.done.connect(self._on_slabs_done)

        self.setWindowTitle(self.tr("Cleave Surface / Slab"))
        self.setWindowFlags(self.windowFlags() | Qt.Tool)  # floats above parent
        self.resize(460, 320)
        self._build_ui()
        self._show_source()
        self._ensure_slabs()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        self._source_group = QGroupBox()
        source_layout = QVBoxLayout(self._source_group)
        self._source_note = QLabel()
        self._source_note.setWordWrap(True)
        self._source_note.setTextFormat(Qt.PlainText)
        source_layout.addWidget(self._source_note)
        row = QHBoxLayout()
        self._choose_bulk = QPushButton()
        self._choose_bulk.clicked.connect(self._load_bulk)
        bind_icon(self._choose_bulk, "open", "accent")
        self._adjust = QPushButton()
        self._adjust.clicked.connect(self._adjust_existing)
        bind_icon(self._adjust, "surface")
        row.addWidget(self._choose_bulk)
        row.addWidget(self._adjust)
        source_layout.addLayout(row)
        self._confirm_bulk = QCheckBox()
        self._confirm_bulk.toggled.connect(self._override_source)
        source_layout.addWidget(self._confirm_bulk)
        self._source_group.setVisible(self._review)
        layout.addWidget(self._source_group)
        self._parameters = QWidget()
        layout.addWidget(self._parameters)
        options = QVBoxLayout(self._parameters)
        options.setContentsMargins(0, 0, 0, 0)

        # ── Miller indices ──
        self._miller_group = QGroupBox(self.tr("Miller Indices"))
        miller_layout = QHBoxLayout()

        miller_layout.addWidget(QLabel("h:"))
        self._h_spin = QSpinBox()
        self._h_spin.setRange(-5, 5)
        self._h_spin.setValue(1)
        self._h_spin.valueChanged.connect(self._on_params_changed)
        miller_layout.addWidget(self._h_spin)

        miller_layout.addWidget(QLabel("k:"))
        self._k_spin = QSpinBox()
        self._k_spin.setRange(-5, 5)
        self._k_spin.setValue(1)
        self._k_spin.valueChanged.connect(self._on_params_changed)
        miller_layout.addWidget(self._k_spin)

        miller_layout.addWidget(QLabel("l:"))
        self._l_spin = QSpinBox()
        self._l_spin.setRange(-5, 5)
        self._l_spin.setValue(1)
        self._l_spin.valueChanged.connect(self._on_params_changed)
        miller_layout.addWidget(self._l_spin)

        self._miller_group.setLayout(miller_layout)
        options.addWidget(self._miller_group)

        # ── Parameters ──
        params_layout = QFormLayout()

        self._layers_spin = QSpinBox()
        self._layers_spin.setRange(1, 100)
        self._layers_spin.setValue(4)
        self._layers_spin.setToolTip(self.tr(
            "Minimum thickness in multiples of the interplanar spacing. "
            "A repeat may contain more than one atomic layer."
        ))
        self._layers_spin.valueChanged.connect(self._on_params_changed)
        self._layers_label = QLabel(self.tr("Plane spacings"))
        params_layout.addRow(self._layers_label, self._layers_spin)

        self._vacuum_spin = QDoubleSpinBox()
        self._vacuum_spin.setRange(0.0, 100.0)
        self._vacuum_spin.setValue(15.0)
        self._vacuum_spin.setSuffix(" Å")
        self._vacuum_spin.setToolTip(self.tr(
            "Total empty gap perpendicular to the surface, split equally on both sides."
        ))
        self._vacuum_spin.valueChanged.connect(self._on_params_changed)
        self._vacuum_label = QLabel(self.tr("Vacuum:"))
        params_layout.addRow(self._vacuum_label, self._vacuum_spin)

        # In-plane supercell (a × b) — the vacuum direction (c) is
        # never expanded; a supercell along c is meaningless for a slab.
        supercell_box = QHBoxLayout()
        self._supercell_a_spin = QSpinBox()
        self._supercell_a_spin.setRange(1, 10)
        self._supercell_a_spin.setValue(1)
        self._supercell_a_spin.valueChanged.connect(self._on_supercell_changed)
        supercell_box.addWidget(self._supercell_a_spin)
        supercell_box.addWidget(QLabel("×"))
        self._supercell_b_spin = QSpinBox()
        self._supercell_b_spin.setRange(1, 10)
        self._supercell_b_spin.setValue(1)
        self._supercell_b_spin.valueChanged.connect(self._on_supercell_changed)
        supercell_box.addWidget(self._supercell_b_spin)
        supercell_box.addStretch(1)
        self._supercell_label = QLabel(self.tr("Supercell (a×b):"))
        self._supercell_label.setToolTip(self.tr(
            "In-plane supercell size (a × b). "
            "The vacuum direction (c) is never expanded."))
        params_layout.addRow(self._supercell_label, supercell_box)

        options.addLayout(params_layout)

        # ── Termination ──
        self._termination_group = QGroupBox(self.tr("Termination"))
        term_layout = QVBoxLayout()
        self._termination_combo = MenuButton()
        self._termination_combo.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._termination_combo.currentIndexChanged.connect(
            self._on_termination_changed)
        term_layout.addWidget(self._termination_combo)
        self._termination_label = QLabel("")
        self._termination_label.setWordWrap(True)
        term_layout.addWidget(self._termination_label)
        self._termination_group.setLayout(term_layout)
        options.addWidget(self._termination_group)

        # ── Preview note ──
        self._preview_hint = QLabel(self.tr(
            "Cut a new face from a bulk crystal. To keep the current film and change "
            "only the gap, choose Structure → Re-box Slab. Rotate the main preview to inspect the cut."))
        self._preview_hint.setWordWrap(True)
        options.addWidget(self._preview_hint)
        self._preview_hint.setVisible(not self._review)

        # ── Error hint ──
        self._hint = QLabel("")
        self._hint.setWordWrap(True)
        # Theme-aware via QLabel[hintKind="error"] in the app QSS.
        self._hint.setProperty("hintKind", "error")
        layout.addWidget(self._hint)

        # ── Status ──
        self._status_label = QLabel("")
        self._status_label.setWordWrap(True)
        layout.addWidget(self._status_label)

        # ── Buttons ──
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self._ok_button = buttons.button(QDialogButtonBox.Ok)
        self._ok_button.setObjectName("runLocal")
        bind_icon(self._ok_button, "surface", "inverse")
        self._ok_button.setText(self.tr("Apply Surface"))
        self._cancel_button = buttons.button(QDialogButtonBox.Cancel)
        self._cancel_button.setText(self.tr("Cancel"))
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _show_source(self) -> None:
        if not self._review:
            return
        self._source_group.setTitle(self.tr("Source for Miller indices"))
        self._choose_bulk.setText(self.tr("Choose bulk crystal…"))
        self._adjust.setText(self.tr("Adjust existing vacuum…"))
        self._confirm_bulk.setText(self.tr("I confirm the current cell is a bulk crystal"))
        self._confirm_bulk.setVisible(
            bool(self._model.atoms.pbc.all()) and
            (self._bulk is None or self._bulk is self._model.atoms))
        if self._bulk is None:
            message = self.tr("Choose the parent bulk crystal for a new face. A finite film "
                              "does not determine the missing layers.")
            try:
                geom = suggested_film(self._model.atoms)
                if geom.gap > 0:
                    message = self.tr("Empty interval normal to {} · {:.2f} Å. ").format(
                        ("bc", "ca", "ab")[geom.axis], geom.gap) + message
            except ValueError:
                pass
        elif self._bulk is self._model.atoms:
            message = self.tr("Using the current cell as bulk. Any vacuum will repeat.")
        else:
            message = self.tr("Parent bulk · {} · {} atoms. Indices refer to this crystal. "
                              "The current film and its surface edits will not be repeated.").format(
                                  self._bulk.get_chemical_formula(empirical=True), len(self._bulk))
        self._source_note.setText(message)
        self._source_note.setMinimumHeight(self._source_note.heightForWidth(365) + 4)
        for section in (self._parameters, self._status_label, self._ok_button):
            section.setVisible(self._bulk is not None)
        self._choose_bulk.setMinimumHeight(self._choose_bulk.sizeHint().height())
        self._adjust.setMinimumHeight(self._adjust.sizeHint().height())
        self._source_group.setMinimumHeight(0)
        self._source_group.setMinimumHeight(self._source_group.minimumSizeHint().height() + 8)
        self.resize(max(self.width(), 496), 526 if self._bulk is not None else 225)

    def _load_bulk(self):
        path, _ = QFileDialog.getOpenFileName(
            self, self.tr("Choose bulk crystal…"), "", FileIO.file_filter(for_writing=False))
        if not path:
            return
        try:
            candidate = FileIO.read(path)
            if not len(candidate) or needs_bulk_reference(candidate):
                raise ValueError
        except (ValueError, OSError, RuntimeError, IndexError):
            self._set_hint("bulk_required")
            return
        self._set_bulk(candidate)

    def _override_source(self, checked):
        self._set_bulk(self._model.atoms if checked else None)

    def _set_bulk(self, source):
        self._cancel_compute()
        self._bulk = source
        self._cache_key = None
        self._slab_infos = []
        self._busy = False
        self._set_hint(None)
        self._show_source()
        self._ensure_slabs()

    def _adjust_existing(self):
        self.rebox_requested.emit()

    # ------------------------------------------------------------------
    # Slab computation (debounced; termination switching reuses cache)
    # ------------------------------------------------------------------

    def _on_params_changed(self, *_args) -> None:
        """Restart the debounce timer so held spinbox arrows recompute once."""
        self._ok_button.setEnabled(False)
        if self._debounce is None:
            self._debounce = QTimer(self)
            self._debounce.setSingleShot(True)
            self._debounce.setInterval(150)
            self._debounce.timeout.connect(self._ensure_slabs)
        self._debounce.start()

    def _ensure_slabs(self) -> None:
        """Recompute the termination list for the current parameters.

        Cached by (miller, layers, vacuum); termination switching only
        re-pushes the cached slab. On failure the OK button is disabled
        and the cause is shown in the hint label (no message boxes —
        the live preview flow should not be blocked).
        """
        if self._bulk is None:
            self._ok_button.setEnabled(False)
            self._rebuild_termination_combo()
            self._status_label.clear()
            self._viewport.set_structure(self._model.atoms, reset_view=False,
                                         bonds=self._model.bonds, fixed=self._model.fixed_flags)
            return
        key = ((self._h_spin.value(), self._k_spin.value(),
                self._l_spin.value()),
               self._layers_spin.value(),
               float(self._vacuum_spin.value()))
        if key == self._cache_key:
            self._ok_button.setEnabled(not self._busy and self._displayed_atoms() is not None)
            return
        self._cache_key = key

        if key[0] == (0, 0, 0):
            # Invalidate any in-flight computation — its result must
            # not overwrite the zero-index error state.
            self._generation += 1
            self._order.cancelled = True
            self._busy = False
            self._slab_infos = []
            self._ok_button.setEnabled(False)
            self._rebuild_termination_combo()
            self._set_hint("zero_miller")
            return

        self._start_compute(key)

    def _start_compute(self, key: tuple) -> None:
        """Run slab generation on the thread pool (the GUI must not
        freeze — pymatgen takes seconds per parameter change).

        A parameter change while a task runs cancels it cooperatively
        (it stops at the next item boundary, ~0.1 s) and starts the new
        computation immediately — the new preview never waits for the
        old termination list to finish."""
        self._generation += 1
        self._order.cancelled = True   # stop the previous task (if any)
        self._order = _ComputeOrder()  # fresh hint for the new task
        self._busy = True
        # Stale protection: drop the old list immediately so items of
        # the PREVIOUS parameters can never be clicked mid-compute.
        self._slab_infos = []
        self._termination_combo.setEnabled(False)
        self._rebuild_termination_combo()
        self._ok_button.setEnabled(False)
        self._status_label.setText(self.tr("Computing slab…"))
        task = _SlabTask(self._result_holder, self._bulk.copy(),
                         key, self._generation, self._order, confirmed_bulk=self._review)
        QThreadPool.globalInstance().start(task)

    def _on_slabs_total(self, generation: int, total: int) -> None:
        """List size announced — build the placeholder slots instantly."""
        if generation != self._generation:
            return
        if total > 0:
            self._slab_infos = [None] * total
        self._termination_combo.setEnabled(True)
        self._rebuild_termination_combo()

    def _on_slab_item(self, generation: int, index: int,
                      info: SlabInfo) -> None:
        """One termination computed — store it and update its menu label
        IN PLACE (the menu structure never changes after ``total``, so an
        open menu does not flicker while items stream in)."""
        if generation != self._generation:
            return
        if index >= len(self._slab_infos):
            self._slab_infos.append(info)  # whole-list fallback (no total)
            self._termination_combo.setEnabled(True)
            # the total is unknown here — re-label ALL items with the
            # growing denominator so earlier entries do not stay
            # "1/1" once a second item arrives
            n = len(self._slab_infos)
            self._termination_combo.addItem("")
            for i in range(n):
                self._termination_combo.setItemText(
                    i,
                    self.tr("{i}/{n} — top: {top}, bottom: {bottom}").format(
                        i=i + 1, n=n,
                        top=_subscript_formula(
                            self._slab_infos[i].top_composition),
                        bottom=_subscript_formula(
                            self._slab_infos[i].bottom_composition),
                    ))
        else:
            self._slab_infos[index] = info
            self._termination_combo.setItemText(
                index,
                self.tr("{i}/{n} — top: {top}, bottom: {bottom}").format(
                    i=index + 1,
                    n=len(self._slab_infos),
                    top=_subscript_formula(info.top_composition),
                    bottom=_subscript_formula(info.bottom_composition),
                ))
        arrived = sum(1 for i in self._slab_infos if i is not None)
        if len(self._slab_infos) > 1:
            self._status_label.setText(
                self.tr("Computing terminations {k}/{n}…").format(
                    k=arrived, n=len(self._slab_infos)))
        # auto-preview: the first item, or the one the user queued by
        # clicking it while it was still computing
        if self._termination_combo.currentIndex() == index:
            self._push_preview()

    def _on_slabs_done(self, generation: int, error,
                       key: tuple) -> None:
        """The CURRENT computation finished (or failed).

        Stale generations (cancelled/superseded tasks) are ignored
        entirely — in particular they must not touch ``_busy``, which
        now tracks the current task only."""
        if generation != self._generation:
            return
        self._busy = False
        if error is not None:
            self._slab_infos = []
            self._ok_button.setEnabled(False)
            self._rebuild_termination_combo()
            self._set_hint("error", str(error))
            self._status_label.setText("")
        else:
            self._ok_button.setEnabled(self._displayed_atoms() is not None and
                                       not (self._debounce and self._debounce.isActive()))
            self._set_hint(None)

    def _rebuild_termination_combo(self) -> None:
        """Re-populate the termination combo, keeping the current index.

        Not-yet-computed slots show a placeholder — the user may click
        them anyway; that click jumps the compute queue.
        """
        index = self._termination_combo.currentIndex()
        self._termination_combo.blockSignals(True)
        self._termination_combo.clear()
        n = len(self._slab_infos)
        for i, info in enumerate(self._slab_infos):
            if info is None:
                label = self.tr("{i}/{n} — computing…").format(i=i + 1, n=n)
            else:
                label = self.tr("{i}/{n} — top: {top}, bottom: {bottom}").format(
                    i=i + 1, n=n,
                    top=_subscript_formula(info.top_composition),
                    bottom=_subscript_formula(info.bottom_composition),
                )
            self._termination_combo.addItem(label)
        self._termination_combo.setCurrentIndex(
            min(max(index, 0), n - 1))
        self._termination_combo.blockSignals(False)

    def _on_termination_changed(self, index: int) -> None:
        if not self._slab_infos or not (0 <= index < len(self._slab_infos)):
            return
        info = self._slab_infos[index]
        if info is None:
            # clicked an unloaded item → jump the compute queue
            self._order.priority = index
            self._status_label.setText(
                self.tr("Termination {k} computing…").format(k=index + 1))
            return
        self._push_preview()

    def _on_supercell_changed(self, *_args) -> None:
        """Supercell expansion reuses the cached slabs (repeat is cheap)."""
        if self._slab_infos:
            self._push_preview()

    def _displayed_atoms(self) -> Atoms | None:
        """The selected slab expanded to the requested in-plane supercell."""
        index = self._termination_combo.currentIndex()
        if not (self._slab_infos and 0 <= index < len(self._slab_infos)):
            return None
        info = self._slab_infos[index]
        if info is None:
            return None  # still computing — no preview yet
        return supercell_in_plane(
            info.atoms, self._supercell_a_spin.value(),
            self._supercell_b_spin.value())

    def _push_preview(self) -> None:
        """Render the selected slab into the viewport.

        bonds=None: the model's bond list is invalid for a different
        atom count — set_structure auto-detects (viewport3d.py:828).
        Model highlights are NOT replayed: indices may exceed the slab
        atom count (set_structure already cleared the selection sets).
        """
        atoms = self._displayed_atoms()
        if atoms is None:
            return
        self._viewport.set_structure(atoms, reset_view=False, bonds=None)
        self._update_info_labels()

    def _update_info_labels(self) -> None:
        atoms = self._displayed_atoms()
        if atoms is None:
            self._termination_label.setText("")
            self._status_label.setText("")
            return
        info = self._slab_infos[self._termination_combo.currentIndex()]
        self._termination_label.setText(
            self.tr("Top: {top}, bottom: {bottom}").format(
                top=_subscript_formula(info.top_composition),
                bottom=_subscript_formula(info.bottom_composition),
            ))
        self._status_label.setText(
            self.tr("{n} atoms · {h} Å film · {v} Å vacuum").format(
                n=len(atoms), h=f"{max(atoms.positions[:, 2]) - min(atoms.positions[:, 2]):.2f}",
                v=f"{self._vacuum_spin.value():.2f}"))

    def _set_hint(self, state: str | None, detail: str = "") -> None:
        """Show/clear the error hint; state is remembered for retranslate."""
        self._hint_state = state
        self._hint_detail = detail
        if state == "zero_miller":
            self._hint.setText(
                self.tr("At least one Miller index must be non-zero."))
        elif state == "bulk_required":
            self._hint.setText(self.tr("Choose a readable three-dimensional bulk crystal without a vacuum layer."))
        elif state == "error":
            self._hint.setText(
                self.tr("Could not create slab:\n{}").format(detail))
        else:
            self._hint.setText("")

    # ------------------------------------------------------------------
    # Accept / reject
    # ------------------------------------------------------------------

    def _on_accept(self) -> None:
        if self._bulk is None:
            return
        if self._debounce is not None and self._debounce.isActive():
            self._debounce.stop()
            self._ensure_slabs()
            if self._busy:
                return
        if self._model.n_atoms == 0:
            QMessageBox.warning(
                self,
                self.tr("No Structure"),
                self.tr("Load a bulk structure before cleaving a surface."),
            )
            return
        # Cleaving rebuilds the structure from scratch — fractional
        # occupancy (disorder) cannot survive it (same policy as the
        # symmetrize confirm). Warn and confirm first.
        if extract_occupancy(self._bulk) is not None and not confirm_disorder_loss(
                self, self.tr("Cleaving")):
            return
        atoms = self._displayed_atoms()
        if atoms is None:
            QMessageBox.warning(
                self,
                self.tr("Cleave Failed"),
                self.tr("Could not create slab."),
            )
            return
        self.result_structure = StructureModel(atoms.copy())
        self.result_structure.set_bulk_reference(self._bulk)
        self._cancel_compute()
        self.accept()

    def reject(self) -> None:
        """Restore the viewport to the real model state before closing."""
        self._cancel_compute()
        self._viewport.set_structure(self._model.atoms, reset_view=False,
                                     bonds=self._model.bonds,
                                     fixed=self._model.fixed_flags)
        self._viewport.set_highlight(self._model.selected_indices)
        self._viewport.set_bond_highlight(self._model.selected_bonds)
        super().reject()

    def _cancel_compute(self) -> None:
        """Stop the pool task and discard its queued emissions.

        Without this the worker computes every remaining termination
        into a dead dialog after close/accept (its holder survives the
        deferred delete for as long as the task runs — seconds of
        pymatgen work). The generation bump also discards emissions
        already queued between close and the deferred delete: a late
        item must not re-push a preview over the restored model.
        """
        self._generation += 1
        self._order.cancelled = True
        if self._debounce is not None:
            self._debounce.stop()

    # ------------------------------------------------------------------
    # Language switching (non-modal/persistent → live retranslate)
    # ------------------------------------------------------------------

    def changeEvent(self, event: QEvent) -> None:
        if event.type() == QEvent.Type.LanguageChange:
            self._retranslate()
        super().changeEvent(event)

    def _retranslate(self) -> None:
        self._show_source()
        self._ok_button.setText(self.tr("Apply Surface"))
        self._cancel_button.setText(self.tr("Cancel"))
        self.setWindowTitle(self.tr("Cleave Surface / Slab"))
        self._miller_group.setTitle(self.tr("Miller Indices"))
        self._layers_label.setText(self.tr("Plane spacings"))
        self._layers_spin.setToolTip(self.tr(
            "Minimum thickness in multiples of the interplanar spacing. "
            "A repeat may contain more than one atomic layer."
        ))
        self._vacuum_label.setText(self.tr("Vacuum:"))
        self._vacuum_spin.setToolTip(self.tr(
            "Total empty gap perpendicular to the surface, split equally on both sides."
        ))
        self._supercell_label.setText(self.tr("Supercell (a×b):"))
        self._supercell_label.setToolTip(self.tr(
            "In-plane supercell size (a × b). "
            "The vacuum direction (c) is never expanded."))
        self._termination_group.setTitle(self.tr("Termination"))
        self._preview_hint.setText(self.tr(
            "Cut a new face from a bulk crystal. To keep the current film and change "
            "only the gap, choose Structure → Re-box Slab. Rotate the main preview to inspect the cut."))
        self._rebuild_termination_combo()
        self._set_hint(self._hint_state, self._hint_detail)
        # only refresh the preview info when a preview is actually
        # shown — mid-compute (no slab yet) this would wipe the
        # "Computing terminations k/n…" status label
        if self._displayed_atoms() is not None:
            self._update_info_labels()
