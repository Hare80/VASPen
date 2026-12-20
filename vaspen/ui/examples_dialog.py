"""Offline examples: a curated, searchable lesson list and independent 3D previews."""

from __future__ import annotations

from functools import partial

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QDialog, QFrame, QHBoxLayout, QHeaderView, QLineEdit, QPushButton,
    QRadioButton, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)

from vaspen.core.examples import SECTIONS, Example, examples_dir, read_catalog
from vaspen.core.file_io import FileIO
from vaspen.core.structure_info import inspect_structure
from vaspen.ui.background import LatestTask
from vaspen.ui.icons import bind_icon, icon
from vaspen.ui.structure_preview import StructurePreview, plain, strong
from vaspen.utils.config import AppConfig


def _read(path, count, cancel):
    atoms = FileIO.read(path)
    if len(atoms) != count:
        raise ValueError("Example does not match catalog")
    if not cancel.is_set():
        return inspect_structure(atoms)


class ExamplesDialog(QDialog):
    """An example is read only when selected. There are no network calls."""

    def __init__(self, parent=None, *, root=None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Example Library"))
        self.resize(1130, 700)
        self._root = root or examples_dir()
        self._zh = AppConfig().language == "zh"
        self._task = LatestTask(self)
        self._task.completed.connect(self._loaded)
        self._item: Example | None = None
        self.inspection = None
        self.path = None
        self.final_path = None
        self._delay = QTimer(self)
        self._delay.setSingleShot(True)
        self._delay.timeout.connect(self._load)
        self._build()
        try:
            self._examples = read_catalog(self._root)
        except (OSError, ValueError):
            self._examples = ()
        self._filter()

    def _build(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(12)
        row = QHBoxLayout()
        row.addWidget(strong(plain(self.tr("Example Library")), 5))
        row.addStretch()
        self._count = plain(role="muted")
        row.addWidget(self._count)
        layout.addLayout(row)
        body = QHBoxLayout()
        body.setSpacing(16)
        left = QWidget()
        left.setMinimumWidth(246)
        left.setMaximumWidth(330)
        column = QVBoxLayout(left)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(8)
        self._search = QLineEdit()
        self._search.setClearButtonEnabled(True)
        self._search.setPlaceholderText(self.tr("Filter by name, formula or file"))
        self._search.textChanged.connect(self._filter)
        column.addWidget(self._search)
        self._list = QTreeWidget()
        self._list.setObjectName("exampleTree")
        self._list.setHeaderHidden(True)
        self._list.setIndentation(14)
        self._list.setUniformRowHeights(True)
        self._list.header().setSectionResizeMode(0, QHeaderView.Stretch)
        self._list.currentItemChanged.connect(self._choose)
        column.addWidget(self._list, 1)
        body.addWidget(left, 3)
        detail = QVBoxLayout()
        detail.setSpacing(10)
        self._preview = StructurePreview(self)
        detail.addWidget(self._preview, 1)
        guide = QFrame()
        guide.setObjectName("libraryCard")
        lesson = QVBoxLayout(guide)
        self._lesson = plain(wrap=True)
        self._file = plain(role="muted", wrap=True)
        self._file.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lesson.addWidget(self._lesson)
        lesson.addWidget(self._file)
        detail.addWidget(guide)
        body.addLayout(detail, 7)
        layout.addLayout(body, 1)

        actions = QHBoxLayout()
        self._initial = QRadioButton(self.tr("Initial"))
        self._final = QRadioButton(self.tr("Final"))
        self._initial.setChecked(True)
        self._final.toggled.connect(self._request)
        actions.addWidget(self._initial)
        actions.addWidget(self._final)
        self._tip = plain(self.tr("Preview only. The current workspace stays unchanged until you open a structure."), role="muted", wrap=True)
        actions.addWidget(self._tip, 1)
        close = QPushButton(self.tr("Cancel"))
        close.clicked.connect(self.reject)
        self._open = QPushButton(self.tr("Open Example"))
        self._open.clicked.connect(self.accept)
        self._open.setObjectName("runLocal")
        bind_icon(self._open, "open", "inverse")
        self._neb = QPushButton(self.tr("Prepare NEB…"))
        self._neb.clicked.connect(self._prepare_neb)
        bind_icon(self._neb, "task", "accent")
        for button in (close, self._neb, self._open):
            button.setAutoDefault(False)
            actions.addWidget(button)
        layout.addLayout(actions)

    def _filter(self):
        text = self._search.text().strip().casefold()
        names = (self.tr("Getting started"), self.tr("Bulk crystals"),
                 self.tr("Surfaces and sheets"), self.tr("Molecules"),
                 self.tr("Disorder and large cells"), self.tr("NEB paths"))
        self._list.blockSignals(True)
        self._list.clear()
        first = selected = None
        count = 0
        for section, title in zip(SECTIONS, names):
            group = QTreeWidgetItem([title])
            group.setFlags(group.flags() & ~Qt.ItemIsSelectable)
            group.setIcon(0, icon("project", "accent"))
            for idx, ex in enumerate(self._examples):
                if ex.section != section:
                    continue
                if text and text not in " ".join(
                        [ex.formula, ex.name_zh, ex.name_en, ex.path, title]).casefold():
                    continue
                label = ex.name_zh if self._zh else ex.name_en
                item = QTreeWidgetItem([label])
                item.setData(0, Qt.UserRole, idx)
                item.setToolTip(0, ex.path)
                group.addChild(item)
                count += 1
                if first is None:
                    first = item
                if self._item == ex:
                    selected = item
            if group.childCount():
                self._list.addTopLevelItem(group)
                group.setExpanded(True)
        self._list.blockSignals(False)
        self._count.setText(self.tr("1 example · available offline") if count == 1 else
                            self.tr("{} examples · available offline").format(count))
        if first is not None:
            self._list.setCurrentItem(selected or first)
        else:
            self._choose(None)

    def _choose(self, current, previous=None):
        idx = current.data(0, Qt.UserRole) if current else None
        self._item = self._examples[idx] if idx is not None else None
        neb = bool(self._item and self._item.final)
        self._final.blockSignals(True)
        self._initial.setChecked(True)
        self._final.blockSignals(False)
        for button in (self._initial, self._final, self._neb):
            button.setVisible(neb)
        self._request()

    def _request(self):
        self._task.cancel()
        self._delay.stop()
        self._open.setEnabled(False)
        self._neb.setEnabled(False)
        self.inspection = self.path = self.final_path = None
        if self._item is None:
            self._lesson.clear()
            self._file.clear()
            self._preview.clear(self.tr("No matching examples.") if self._examples else
                                self.tr("The bundled examples are missing or incomplete."))
            return
        self._lesson.setText(self._item.guide_zh if self._zh else self._item.guide_en)
        self._file.setText(self._item.final if self._final.isChecked() else self._item.path)
        self._preview.clear(self.tr("Reading example…"))
        self._delay.start(65)

    def _load(self):
        try:
            self.path = self._item.file(self._root, final=self._final.isChecked())
        except (ValueError, OSError):
            self._loaded(None, "unavailable")
            return
        self._task.start(partial(_read, self.path, self._item.sites))

    def _loaded(self, data, error):
        if error or not data or not self._item:
            self._preview.clear(self.tr("Cannot read this example. Check the installation."))
            return
        self.inspection = data
        item = self._item
        self._preview.display(data, formula=item.formula,
                              name=item.name_zh if self._zh else item.name_en,
                              source=self.tr("Example"))
        self._open.setEnabled(True)
        self._neb.setEnabled(bool(item.final))

    def _prepare_neb(self):
        try:
            self.path = self._item.file(self._root)
            self.final_path = self._item.file(self._root, final=True)
        except (ValueError, OSError):
            self._loaded(None, "unavailable")
            return
        self.accept()

    def done(self, result):
        self._delay.stop()
        self._task.cancel()
        super().done(result)
