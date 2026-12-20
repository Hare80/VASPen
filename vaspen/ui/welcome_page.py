"""Welcome page — shown in the central stack when no structure is loaded.

Standard layout: title, tagline, a recent-projects section (New/Open
Project quick actions + list), a recent-files list (click selects,
double-click/Enter opens), New Structure / Open / Browse buttons, and
a drag-and-drop hint. Both recent lists share the same interaction
rules (click selects, double-click/Enter opens). All strings live in
the "WelcomePage" i18n context (enforced by tests/test_i18n.py); the
widget is persistent (never destroyed), so it implements
changeEvent/_retranslate per DEVELOPMENT.md §11.2.

No stylesheet, no hardcoded colors — the theme's palette + QSS rules
style every widget here (DEVELOPMENT.md §7.9); the title uses a code-level
QFont (the no-font-rules policy covers QSS only).
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtGui import QBrush, QFont, QPalette
from PySide6.QtWidgets import (
    QBoxLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from vaspen.ui.brand import BrandPanel
from vaspen.ui.icons import bind_icon, icon
from vaspen.ui.path_state import FileAvailability


class WelcomePage(QWidget):
    """Empty-state landing page with recent projects/files and quick
    actions."""

    open_file_requested = Signal(str)   # full path (double-click / Enter)
    new_requested = Signal()
    open_requested = Signal()           # open the SELECTED recent file
    browse_requested = Signal()         # file dialog
    new_project_requested = Signal()
    browse_project_requested = Signal()  # project directory dialog
    open_project_requested = Signal(str)  # project root (recent list)
    new_run_requested = Signal()
    examples_requested = Signal()
    materials_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.availability = FileAvailability(self)
        self.availability.changed.connect(self._show_availability)
        self._build_ui()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setWidgetResizable(True)
        outer.addWidget(scroll)
        body = QWidget()
        scroll.setWidget(body)
        canvas = QHBoxLayout(body)
        canvas.setContentsMargins(24, 20, 24, 20)
        content = QWidget()
        content.setMaximumWidth(900)
        canvas.addWidget(content, 1)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(16)
        layout.addStretch(1)

        self._title = BrandPanel(content)
        self._title.setFixedHeight(148)
        layout.addWidget(self._title)

        quick = QHBoxLayout()
        self._tagline = QLabel()
        self._tagline.setWordWrap(True)
        quick.addWidget(self._tagline, 1)
        self._examples = QPushButton()
        self._examples.clicked.connect(self.examples_requested)
        bind_icon(self._examples, "examples", "accent")
        quick.addWidget(self._examples)
        self._mp = QPushButton("Materials Project")
        self._mp.clicked.connect(self.materials_requested)
        bind_icon(self._mp, "database", "accent")
        quick.addWidget(self._mp)
        self._new_run = QPushButton()
        self._new_run.setObjectName("runLocal")
        bind_icon(self._new_run, "task", "inverse")
        self._new_run.clicked.connect(self.new_run_requested)
        quick.addWidget(self._new_run)
        layout.addLayout(quick)

        self._columns = QBoxLayout(QBoxLayout.LeftToRight)
        self._columns.setSpacing(16)
        layout.addLayout(self._columns)

        def recent_section():
            card = QFrame()
            card.setObjectName("recentCard")
            section = QVBoxLayout(card)
            section.setContentsMargins(15, 14, 15, 14)
            section.setSpacing(10)
            caption = QLabel()
            font = QFont(self.font())
            font.setWeight(QFont.DemiBold)
            font.setPointSizeF(max(10.0, font.pointSizeF() + 1.5))
            caption.setFont(font)
            section.addWidget(caption)
            items = QListWidget()
            items.setObjectName("recentList")
            items.setUniformItemSizes(True)
            items.setFrameShape(QFrame.NoFrame)
            items.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            items.setVerticalScrollMode(QListWidget.ScrollPerPixel)
            items.setTextElideMode(Qt.ElideMiddle)
            items.setFixedHeight(164)
            section.addWidget(items)
            empty = QLabel()
            empty.setFixedHeight(164)
            empty.setProperty("role", "muted")
            empty.setWordWrap(True)
            empty.setAlignment(Qt.AlignCenter)
            section.addWidget(empty)
            actions = QHBoxLayout()
            actions.setSpacing(7)
            section.addLayout(actions)
            self._columns.addWidget(card, 1)
            return caption, items, empty, actions

        (self._recent_projects_label, self._project_list,
         self._no_projects_label, projects) = recent_section()
        self._project_list.itemActivated.connect(self._on_project_activated)
        self._new_project_btn = QPushButton()
        bind_icon(self._new_project_btn, "new-project")
        self._new_project_btn.clicked.connect(self.new_project_requested)
        projects.addWidget(self._new_project_btn)
        projects.addStretch()
        self._browse_project_btn = QPushButton()
        bind_icon(self._browse_project_btn, "open", "accent")
        self._browse_project_btn.clicked.connect(self.browse_project_requested)
        projects.addWidget(self._browse_project_btn)

        (self._recent_label, self._recent_list,
         self._no_recent_label, files) = recent_section()
        self._recent_list.itemActivated.connect(self._on_item_activated)
        self._recent_list.itemSelectionChanged.connect(self._update_open_enabled)
        self._new_btn = QPushButton()
        self._new_btn.clicked.connect(self.new_requested)
        files.addWidget(self._new_btn)
        files.addStretch()
        self._browse_btn = QPushButton()
        self._browse_btn.clicked.connect(self.browse_requested)
        files.addWidget(self._browse_btn)
        self._open_btn = QPushButton()
        self._open_btn.clicked.connect(self.open_requested)
        files.addWidget(self._open_btn)

        self._dbl_hint = QLabel()
        self._hint = QLabel()
        for hint in (self._dbl_hint, self._hint):
            hint.setProperty("role", "muted")
            hint.setAlignment(Qt.AlignCenter)
        self._hint.setWordWrap(True)
        hints = QVBoxLayout()
        hints.setSpacing(4)
        hints.addWidget(self._dbl_hint)
        hints.addWidget(self._hint)
        layout.addLayout(hints)
        layout.addStretch(2)
        self._retranslate()
        self.set_recent_files([])
        self.set_recent_projects([])

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        # A vertical start page stays usable next to a wide project dock.
        self._columns.setDirection(
            QBoxLayout.TopToBottom if event.size().width() < 780
            else QBoxLayout.LeftToRight)

    # ------------------------------------------------------------------
    # Recent files
    # ------------------------------------------------------------------

    def set_recent_files(self, files: list[str]) -> None:
        """Fill the recent list (filename + full-path tooltip). An
        empty list hides the list and shows the hint label. A prior
        selection is preserved by path (refreshes happen live — e.g.
        on language switch — and must not silently drop the user's
        selection)."""
        selected = self.selected_file()
        self._recent_list.clear()
        for fp in files:
            item = QListWidgetItem(icon("cell", "muted"), Path(fp).name)
            item.setToolTip(fp)
            item.setData(Qt.ItemDataRole.UserRole, fp)
            self._recent_list.addItem(item)
            if selected is not None and fp == selected:
                self._recent_list.setCurrentItem(item)
        has_files = bool(files)
        self._recent_list.setVisible(has_files)
        self._dbl_hint.setVisible(has_files)
        self._no_recent_label.setVisible(not has_files)
        self._update_open_enabled()
        self.refresh_paths()

    def selected_file(self) -> str | None:
        """Full path of the currently selected recent file (None if no
        selection — the Open button is disabled then anyway)."""
        item = self._recent_list.currentItem()
        if item is None or not item.flags() & Qt.ItemIsEnabled:
            return None
        return item.data(Qt.ItemDataRole.UserRole)

    def _update_open_enabled(self) -> None:
        self._open_btn.setEnabled(self.selected_file() is not None)

    def _on_item_activated(self, item: QListWidgetItem) -> None:
        # itemActivated = double-click OR Enter.
        if item.flags() & Qt.ItemIsEnabled:
            self.open_file_requested.emit(item.data(Qt.ItemDataRole.UserRole))

    # ------------------------------------------------------------------
    # Recent projects
    # ------------------------------------------------------------------

    def set_recent_projects(self, projects: list[str]) -> None:
        """Fill the recent-projects list (folder name + full-path
        tooltip). Same interaction and refresh rules as the
        recent-files list: a prior selection is preserved by path
        (live refreshes — language switch, opening a project — must
        not silently drop the user's selection)."""
        current = self._project_list.currentItem()
        selected = (current.data(Qt.ItemDataRole.UserRole)
                    if current is not None else None)
        self._project_list.clear()
        for fp in projects:
            item = QListWidgetItem(icon("project", "accent"), Path(fp).name)
            item.setToolTip(fp)
            item.setData(Qt.ItemDataRole.UserRole, fp)
            self._project_list.addItem(item)
            if selected is not None and fp == selected:
                self._project_list.setCurrentItem(item)
        has_projects = bool(projects)
        self._project_list.setVisible(has_projects)
        self._no_projects_label.setVisible(not has_projects)
        self.refresh_paths()

    def _on_project_activated(self, item: QListWidgetItem) -> None:
        # itemActivated = double-click OR Enter.
        if item.flags() & Qt.ItemIsEnabled:
            self.open_project_requested.emit(item.data(Qt.ItemDataRole.UserRole))

    def _entries(self):
        for listing, project in ((self._recent_list, False), (self._project_list, True)):
            for index in range(listing.count()):
                item = listing.item(index)
                value = item.data(Qt.UserRole)
                path = Path(value)
                yield item, value, path / "project.json" if project else path, project

    def refresh_paths(self):
        self.availability.check(entry[2] for entry in self._entries())
        if self.availability.missing:
            self._show_availability(self.availability.missing)

    def showEvent(self, event):
        super().showEvent(event)
        self.refresh_paths()

    def _show_availability(self, missing):
        faded = self.palette().brush(QPalette.Disabled, QPalette.Text)
        for item, value, path, project in self._entries():
            absent = path in missing
            item.setFlags(item.flags() & ~Qt.ItemIsEnabled if absent
                          else item.flags() | Qt.ItemIsEnabled)
            item.setForeground(faded if absent else QBrush())
            item.setIcon(icon("project" if project else "cell",
                              "disabled" if absent else ("accent" if project else "muted")))
            item.setToolTip(self.tr("Unavailable or moved") + "\n" + value if absent else value)
            item.setData(Qt.AccessibleDescriptionRole, self.tr("Unavailable or moved") if absent else "")
        self._update_open_enabled()

    # ------------------------------------------------------------------
    # i18n (persistent widget — re-applied on live language switch)
    # ------------------------------------------------------------------

    def changeEvent(self, event: QEvent) -> None:
        if event.type() == QEvent.Type.LanguageChange:
            self._retranslate()
        super().changeEvent(event)

    def _retranslate(self) -> None:
        self._tagline.setText(self.tr(
            "Choose a structure to export input files or start a local calculation."))
        self._new_run.setText(self.tr("New Calculation…"))
        self._examples.setText(self.tr("Examples"))
        self._recent_projects_label.setText(self.tr("Recent Projects"))
        self._no_projects_label.setText(self.tr("(No recent projects)"))
        self._new_project_btn.setText(self.tr("New Project..."))
        self._browse_project_btn.setText(self.tr("Open Project..."))
        self._browse_project_btn.setToolTip(
            self.tr("Choose a project folder"))
        self._recent_label.setText(self.tr("Recent Files"))
        self._dbl_hint.setText(self.tr("Double-click to open a file"))
        self._no_recent_label.setText(self.tr("(No recent files)"))
        self._new_btn.setText(self.tr("New Structure..."))
        self._open_btn.setText(self.tr("Open"))
        self._open_btn.setToolTip(self.tr("Open the selected file"))
        self._browse_btn.setText(self.tr("Browse..."))
        self._hint.setText(self.tr(
            "Drag and drop a structure file anywhere in this window."))
