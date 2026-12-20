"""Project panel — structures/runs tree for a calculation project.

Left dock showing the open project (§7.15): a Structures group and a
Runs group with status labels. Double-click opens things into the main
window; a context menu on a run changes its status or deletes the run
(manifest entry + directory). Runs are CREATED by the Generate All
dialog ("Current project (new run)" destination) and by the MCP
``create_run``/``neb_setup`` tools — this panel manages and consumes.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QEvent, QSignalBlocker, QUrl, Qt, Signal
from PySide6.QtGui import QAction, QBrush, QDesktopServices, QPalette
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMenu,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from vaspen.core.file_io import resolve_format
from vaspen.core.project import RUN_STATUSES, Project
from vaspen.core.runner import STDOUT_NAME
from vaspen.ui.icons import bind_icon, icon
from vaspen.ui.path_state import FileAvailability

#: Column indices of the tree.
_COL_NAME = 0
_COL_STATUS = 1


class ProjectPanel(QWidget):
    """Project tree: structures + runs with statuses."""

    structure_open_requested = Signal(str)   # structure file path
    run_open_requested = Signal(str)         # run POSCAR path
    run_status_change_requested = Signal(str, str)  # run id, status
    run_parameters_requested = Signal(str)           # run id
    run_local_requested = Signal(str)                # run id
    new_run_requested = Signal()
    show_job_requested = Signal(str)
    run_selected = Signal(str)
    stop_job_requested = Signal(str)                 # run id
    run_deleted = Signal(str)                        # run id
    file_open_requested = Signal(str)                # text file path
    add_current_structure_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._project: Project | None = None
        self._availability = FileAvailability(self)
        self._availability.changed.connect(self._mark_structure_paths)
        self._job_is_running = None  # callable(run_id) -> bool

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 4, 6, 6)
        layout.setSpacing(5)

        self._header = QLabel(self.tr("No project open"))
        self._header.setTextFormat(Qt.TextFormat.PlainText)
        self._header.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        font = self._header.font()
        font.setBold(True)
        self._header.setFont(font)
        header = QHBoxLayout()
        header.addWidget(self._header, 1)
        self._new_run = QPushButton(self.tr("New Calculation…"))
        self._new_run.setProperty("role", "subtle")
        bind_icon(self._new_run, "task", "accent")
        self._new_run.clicked.connect(self.new_run_requested)
        header.addWidget(self._new_run)
        layout.addLayout(header)

        self._tree = QTreeWidget(self)
        self._tree.setObjectName("projectTree")
        self._tree.setColumnCount(2)
        self._tree.setHeaderLabels(
            [self.tr("Item"), self.tr("Status / Type")])
        self._tree.setRootIsDecorated(True)
        self._tree.setUniformRowHeights(True)
        self._tree.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._tree.setIndentation(15)
        self._tree.header().setStretchLastSection(False)
        self._tree.header().setSectionResizeMode(0, QHeaderView.Stretch)
        self._tree.header().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self._tree.itemSelectionChanged.connect(self._update_controls)
        self._tree.itemExpanded.connect(self._on_expanded)
        self._tree.setMouseTracking(True)
        self._tree.itemEntered.connect(self._on_hover)
        self._tree.itemDoubleClicked.connect(self._on_double_clicked)
        self._tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._tree.customContextMenuRequested.connect(self._on_context_menu)
        layout.addWidget(self._tree, 1)

        self._hint = QLabel()
        self._hint.setWordWrap(True)
        layout.addWidget(self._hint)
        actions = QHBoxLayout()
        self._submit = QPushButton()
        self._submit.setObjectName("runLocal")
        bind_icon(self._submit, "play", "inverse")
        self._submit.clicked.connect(self._activate_run)
        actions.addWidget(self._submit, 1)
        self._output = QPushButton()
        bind_icon(self._output, "log")
        self._output.clicked.connect(self._open_output)
        actions.addWidget(self._output)
        layout.addLayout(actions)

        self.refresh()

    # -- public ----------------------------------------------------------

    def set_project(self, project: Project | None) -> None:
        self._project = project
        self._tree.clear()
        self.refresh()
        if project and project.runs:
            self.select_run(project.runs[-1]["id"])

    def selected_run(self) -> str:
        item = self._selected()
        if item and item.data(0, Qt.UserRole) == "run-file":
            item = item.parent()
        if item and item.data(0, Qt.UserRole) == "run":
            return item.data(1, Qt.UserRole)
        return ""

    def select_run(self, run_id: str) -> None:
        root = self._tree.topLevelItem(1)
        if root is not None:
            for i in range(root.childCount()):
                item = root.child(i)
                if item.data(1, Qt.UserRole) == run_id:
                    root.setExpanded(True)
                    if not item.childCount():
                        self._update_files(item)
                    self._tree.setCurrentItem(item)
                    self._tree.scrollToItem(item)
                    return

    def _live(self, run_id: str) -> bool:
        return bool(run_id and self._job_is_running and self._job_is_running(run_id))

    def _update_controls(self) -> None:
        has_runs = bool(self._project and self._project.runs)
        run_id = self.selected_run()
        self._submit.setVisible(has_runs)
        self._tree.setVisible(self._project is not None)
        self._submit.setEnabled(bool(run_id))
        self._submit.setText(self.tr("View Job") if self._live(run_id)
                             else self.tr("Run Locally…"))
        self._output.setText(self.tr("View Output"))
        self._output.setVisible(has_runs)
        self._output.setEnabled(bool(
            run_id and self._project and
            (self._project.run_dir(run_id) / STDOUT_NAME).is_file()))
        self._hint.setVisible(not has_runs)
        self._hint.setText(
            self.tr("Click New Calculation to prepare the first run.")
            if self._project else
            self.tr("Choose File → New Project or Open Project to run VASP locally."))
        self.run_selected.emit(run_id)

    def _activate_run(self) -> None:
        run_id = self.selected_run()
        if self._live(run_id):
            self.show_job_requested.emit(run_id)
        elif run_id:
            self.run_local_requested.emit(run_id)

    def _open_output(self) -> None:
        run_id = self.selected_run()
        if run_id and self._project:
            self.file_open_requested.emit(
                str(self._project.run_dir(run_id) / STDOUT_NAME))

    def refresh(self) -> None:
        """Rebuild the tree from the current project manifest.

        Live refreshes (a running calculation producing new files)
        must not yank the user's place: expansion and selection are
        carried across the rebuild."""
        with QSignalBlocker(self._tree):
            self._rebuild_tree()
        self._update_controls()
        self.refresh_availability()

    def refresh_availability(self):
        paths = ([self._project.root / row["file"] for row in self._project.structures]
                 if self._project else [])
        self._availability.check(paths)

    def _mark_structure_paths(self, missing):
        root = self._tree.topLevelItem(0)
        if not root or not self._project:
            return
        muted = self.palette().brush(QPalette.Disabled, QPalette.Text)
        for index, entry in enumerate(self._project.structures):
            item = root.child(index)
            if not item or item.data(1, Qt.UserRole) != entry["id"]:
                continue
            absent = self._project.root / entry["file"] in missing
            item.setDisabled(absent)
            item.setIcon(0, icon("cell", "disabled" if absent else "default"))
            item.setToolTip(0, self.tr("Unavailable or moved") if absent else "")
            for col in (0, 1):
                item.setForeground(col, muted if absent else QBrush())

    def _rebuild_tree(self) -> None:
        expanded = {item.text(0) for item in self._expanded_items()}
        groups = [self._tree.topLevelItem(i).isExpanded()
                  for i in range(self._tree.topLevelItemCount())]
        scroll = self._tree.verticalScrollBar().value()
        selected = self._selected()
        selected_key = self._item_key(selected)
        self._tree.clear()
        if self._project is None:
            self._header.setText(self.tr("No project open"))
            self._header.setToolTip("")
            return
        self._header.setText(self._project.name)
        self._header.setToolTip(str(self._project.root))

        structures_root = QTreeWidgetItem(
            [self.tr("Structures"), ""])
        structures_root.setIcon(0, icon("project", "accent"))
        for entry in self._project.structures:
            item = QTreeWidgetItem(
                [entry["id"], entry.get("formula", "")])
            item.setData(0, Qt.ItemDataRole.UserRole, "structure")
            item.setIcon(0, icon("cell"))
            item.setData(1, Qt.ItemDataRole.UserRole, entry["id"])
            structures_root.addChild(item)
        self._tree.addTopLevelItem(structures_root)
        structures_root.setExpanded(not groups or groups[0])

        runs_root = QTreeWidgetItem([self.tr("Runs"), ""])
        runs_root.setIcon(0, icon("project", "accent"))
        selected_run = (selected_key[1] if selected_key and selected_key[0] == "run-file"
                        else selected_key[2] if selected_key else None)
        for entry in self._project.runs:
            status = entry.get("status", "")
            item = QTreeWidgetItem([entry["id"], self._status_label(status)])
            symbol, tone = {
                "running": ("play", "positive"),
                "failed": ("error", "danger"),
                "done": ("check", "positive"),
            }.get(status, ("run", "accent"))
            item.setIcon(0, icon(symbol, tone))
            item.setToolTip(1, status)
            item.setData(0, Qt.ItemDataRole.UserRole, "run")
            item.setData(1, Qt.ItemDataRole.UserRole, entry["id"])
            item.setToolTip(0, entry["id"])
            # Do not recursively list every dormant calculation (or
            # read every run.json) merely to display project headings.
            item.setChildIndicatorPolicy(QTreeWidgetItem.ShowIndicator)
            if entry["id"] in expanded or entry["id"] == selected_run:
                self._update_files(item)
            runs_root.addChild(item)
        self._tree.addTopLevelItem(runs_root)
        runs_root.setExpanded(not groups or groups[1])
        # expansion only sticks once the root is IN the tree
        for i in range(runs_root.childCount()):
            item = runs_root.child(i)
            if item.text(0) in expanded:
                item.setExpanded(True)
        if selected_key:
            for root in (structures_root, runs_root):
                for i in range(root.childCount()):
                    item = root.child(i)
                    if self._item_key(item) == selected_key:
                        self._tree.setCurrentItem(item)
                    if item.text(0) == selected_key[1] and root is runs_root:
                        for j in range(item.childCount()):
                            if self._item_key(item.child(j)) == selected_key:
                                self._tree.setCurrentItem(item.child(j))
        self._tree.verticalScrollBar().setValue(scroll)

    @staticmethod
    def _item_key(item):
        if item is None:
            return None
        kind = item.data(0, Qt.UserRole)
        parent_id = item.parent().text(0) if kind == "run-file" else ""
        return kind, parent_id, item.data(1, Qt.UserRole)

    def _on_expanded(self, item: QTreeWidgetItem) -> None:
        if item.data(0, Qt.UserRole) == "run":
            self._update_files(item)

    def _on_hover(self, item: QTreeWidgetItem, column: int) -> None:
        if column or item.data(0, Qt.UserRole) != "run":
            return
        run_id = item.data(1, Qt.UserRole)
        summary = self._run_tooltip(run_id)
        item.setToolTip(0, f"{run_id}\n{summary}" if summary else run_id)

    def _update_files(self, item: QTreeWidgetItem) -> None:
        run_id = item.data(1, Qt.UserRole)
        folder = self._project.run_dir(run_id)
        files = self._project.run_files(run_id)
        existing = {item.child(i).text(0): item.child(i)
                    for i in range(item.childCount())}
        names = {str(rel) for rel in files}
        for name, child in existing.items():
            if name not in names:
                item.removeChild(child)
        for i, rel in enumerate(files):
            if str(rel) in existing:
                continue
            kind = _file_kind_text(rel)
            label = {"text": self.tr("text"), "structure": self.tr("structure"),
                     "binary": self.tr("binary")}[kind]
            child = QTreeWidgetItem([str(rel), label])
            child.setData(0, Qt.UserRole, "run-file")
            child.setData(1, Qt.UserRole, str(rel))
            child.setToolTip(0, str(folder / rel))
            item.insertChild(i, child)

    def refresh_live(self, run_ids: set[str]) -> None:
        """Update only active file lists, leaving tree focus and scroll intact."""
        root = self._tree.topLevelItem(1)
        if root is None:
            return
        selected = self.selected_run()
        for i in range(root.childCount()):
            item = root.child(i)
            run_id = item.data(1, Qt.UserRole)
            if run_id in run_ids and (item.isExpanded() or run_id == selected):
                self._update_files(item)
        self._update_controls()

    def _expanded_items(self) -> list:
        """Expanded run rows (top-level Structures/Runs roots are
        re-expanded unconditionally)."""
        roots = [self._tree.topLevelItem(i)
                 for i in range(self._tree.topLevelItemCount())]
        out = []
        for root in roots:
            for i in range(root.childCount()):
                child = root.child(i)
                if child.isExpanded():
                    out.append(child)
        return out

    # -- interactions ----------------------------------------------------

    def _selected(self) -> QTreeWidgetItem | None:
        items = self._tree.selectedItems()
        return items[0] if items else None

    def _on_double_clicked(self, item: QTreeWidgetItem, _col: int) -> None:
        if self._project is None:
            return
        kind = item.data(0, Qt.ItemDataRole.UserRole)
        ident = item.data(1, Qt.ItemDataRole.UserRole)
        if kind == "structure":
            try:
                self.structure_open_requested.emit(
                    str(self._project.structure_path(ident)))
            except ValueError:
                self.refresh_availability()
        elif kind == "run":
            # the run ROW is the calculation object — its editor opens
            # here (MS convention); files open via the file children
            self.run_parameters_requested.emit(ident)
        elif kind == "run-file":
            rel = item.data(1, Qt.ItemDataRole.UserRole)
            run_id = item.parent().data(1, Qt.ItemDataRole.UserRole)
            path = self._project.run_dir(run_id) / rel
            # text first: run.json's .json suffix would otherwise
            # classify as a (non-ASE) structure and hang the opener
            if _is_text_file(path):
                self.file_open_requested.emit(str(path))
            elif _is_structure_file(path):
                self.structure_open_requested.emit(str(path))
            else:
                QDesktopServices.openUrl(
                    QUrl.fromLocalFile(str(self._project.run_dir(run_id))))

    def _on_context_menu(self, pos) -> None:
        if self._project is None:
            return
        item = self._tree.itemAt(pos)
        if item is None:
            return
        kind = item.data(0, Qt.ItemDataRole.UserRole)
        ident = item.data(1, Qt.ItemDataRole.UserRole)
        menu = QMenu(self)
        if kind == "run-file":
            rel = item.data(1, Qt.ItemDataRole.UserRole)
            run_id = item.parent().data(1, Qt.ItemDataRole.UserRole)
            path = self._project.run_dir(run_id) / rel
            act_open = menu.addAction(self.tr("Open"))
            act_open.triggered.connect(
                lambda: self._on_double_clicked(item, 0))
            act_reveal = menu.addAction(self.tr("Show in Explorer"))
            act_reveal.triggered.connect(
                lambda: QDesktopServices.openUrl(
                    QUrl.fromLocalFile(str(path.parent))))
        elif kind == "run":
            act_params = menu.addAction(self.tr("Edit Inputs…"))
            act_params.triggered.connect(
                lambda: self.run_parameters_requested.emit(ident))
            live = self._live(ident)
            if live:
                act_stop = menu.addAction(self.tr("Stop Job"))
                act_stop.triggered.connect(
                    lambda: self.stop_job_requested.emit(ident))
            else:
                act_run = menu.addAction(self.tr("Run Locally…"))
                act_run.triggered.connect(
                    lambda: self.run_local_requested.emit(ident))
            menu.addSeparator()
            entry = self._project.run_entry(ident)
            status_menu = menu.addMenu(self.tr("Set Status"))
            status_menu.setEnabled(not live)
            # manual-legal statuses only: "running" belongs to the
            # launcher; "done" claims outputs that must exist
            has_outputs = self._project._has_outputs(ident)
            for status in RUN_STATUSES:
                if status == "running":
                    continue
                act: QAction = status_menu.addAction(self._status_label(status))
                act.setCheckable(True)
                act.setChecked(entry.get("status") == status)
                if status == "done" and not has_outputs:
                    act.setEnabled(False)
                act.triggered.connect(
                    lambda checked=False, s=status, i=ident:
                    self.run_status_change_requested.emit(i, s))
            act_del = menu.addAction(self.tr("Delete Run..."))
            act_del.setEnabled(not live)
            act_del.triggered.connect(
                lambda checked=False, i=ident: self._on_delete_run(i))
        elif kind == "structure":
            act_open = menu.addAction(self.tr("Open"))
            act_open.triggered.connect(
                lambda: self._on_double_clicked(item, 0))
            menu.addSeparator()
            act_add = menu.addAction(
                self.tr("Add Current Structure Here"))
            act_add.triggered.connect(
                self.add_current_structure_requested.emit)
        else:
            # group headers
            if kind is None and item.text(0) == self.tr("Structures"):
                act_add = menu.addAction(
                    self.tr("Add Current Structure"))
                act_add.triggered.connect(
                    self.add_current_structure_requested.emit)
        if not menu.isEmpty():
            menu.exec(self._tree.viewport().mapToGlobal(pos))

    def set_job_running_predicate(self, predicate) -> None:
        """callable(run_id) -> bool: is a local job live for this run?
        The context menu swaps Run Locally for Stop Job accordingly."""
        self._job_is_running = predicate

    def _on_delete_run(self, run_id: str) -> None:
        """Confirm, then remove the run (manifest entry + directory)."""
        if self._project is None:
            return
        entry = self._project.run_entry(run_id)
        run_dir = self._project.run_dir(run_id)
        if entry.get("status") in ("submitted", "running"):
            QMessageBox.warning(
                self, self.tr("Delete Run"),
                self.tr("Run {} is {} — refusing to delete it. Set its "
                        "status to inputs-ready/done/failed first.")
                .format(run_id, entry["status"]))
            return
        message = self.tr("Delete run {} and its whole directory?\n\n{}"
                          ).format(run_id, run_dir)
        if self._project._has_outputs(run_id) or (run_dir / STDOUT_NAME).exists():
            message += "\n\n" + self.tr(
                "The run already contains calculation outputs — they "
                "will be deleted with it.")
        reply = QMessageBox.question(self, self.tr("Delete Run"), message)
        if reply != QMessageBox.Yes:
            return
        try:
            self._project.remove_run(run_id)
        except (OSError, ValueError) as e:
            QMessageBox.critical(self, self.tr("Delete Run"), str(e))
            return
        self.refresh()
        self.run_deleted.emit(run_id)

    def _run_tooltip(self, run_id: str) -> str:
        """One-line parameter summary from the run's provenance card."""
        if self._project is None:
            return ""
        params = self._project.run_parameters(run_id)
        parts = [f"{key}: {value}" for key, value in params.items()
                 if key in ("preset", "functional", "kpoints_mode")]
        return " · ".join(parts)

    # -- i18n --------------------------------------------------------------

    def changeEvent(self, event: QEvent) -> None:
        if event.type() == QEvent.Type.LanguageChange:
            self._retranslate()
        super().changeEvent(event)

    def _retranslate(self) -> None:
        """Re-apply every tr() string (persistent panel, §11.2)."""
        self._new_run.setText(self.tr("New Calculation…"))
        self._header.setText(
            self._project.name if self._project is not None
            else self.tr("No project open"))
        self._tree.setHeaderLabels(
            [self.tr("Item"), self.tr("Status / Type")])
        self.refresh()


    def _status_label(self, status: str) -> str:
        # Keep stable values in the manifest, item tooltip and emitted signals.
        return {
            "inputs-ready": self.tr("inputs-ready"),
            "submitted": self.tr("submitted"),
            "running": self.tr("running"),
            "done": self.tr("done"),
            "failed": self.tr("failed"),
        }.get(status, status)


def _is_structure_file(path: Path) -> bool:
    """Structure-like files open in the 3D viewport."""
    return resolve_format(str(path)) is not None


_TEXT_NAMES = ("INCAR", "KPOINTS", "OSZICAR", "OUTCAR",
               STDOUT_NAME.upper(),
               "EIGENVAL", "DOSCAR", "IBZKPT", "XDATCAR", "PROCAR",
               "POTCAR")


def _is_text_file(path: Path) -> bool:
    """Known VASP text files (and .json/.txt) open in the viewer."""
    if path.suffix.lower() in (".json", ".txt"):
        return True
    return path.name.upper() in _TEXT_NAMES


def _file_kind_text(rel: Path) -> str:
    """Second-column hint for a run file row (text check FIRST — see
    the double-click branch comment)."""
    if _is_text_file(rel):
        return "text"
    if _is_structure_file(rel):
        return "structure"
    return "binary"
