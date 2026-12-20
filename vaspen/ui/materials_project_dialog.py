"""Explicit Materials Project lookup. Neither the active file nor its path is queried."""

from __future__ import annotations

from collections import OrderedDict
from functools import partial
import os

from ase.data import atomic_names, atomic_numbers
from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QDialog, QFrame, QHBoxLayout, QHeaderView,
    QLineEdit, QProgressBar, QPushButton, QSizePolicy, QStackedWidget, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from vaspen.core.materials_project import (
    DASHBOARD, MATERIAL_URL, PAGE_SIZE, Material, SearchPage, valid_key,
)
from vaspen.core.structure_info import inspect_structure
from vaspen.ui.background import LatestTask
from vaspen.ui.icons import bind_icon, icon
from vaspen.ui.mp_network import search
from vaspen.ui.structure_preview import StructurePreview, chemical_text, plain, strong
from vaspen.utils.config import AppConfig

# Display names describe chemistry only. A formula alone cannot identify
# the phase or crystal prototype. Space groups are shown separately.
_ELEMENTS_ZH = dict(zip(
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U".split(),
    "氢氦锂铍硼碳氮氧氟氖钠镁铝硅磷硫氯氩钾钙钪钛钒铬锰铁钴镍铜锌镓锗砷硒溴氪铷锶钇锆铌钼锝钌铑钯银镉铟锡锑碲碘氙铯钡镧铈镨钕钷钐铕钆铽镝钬铒铥镱镥铪钽钨铼锇铱铂金汞铊铅铋钋砹氡钫镭锕钍镤铀",
    strict=True,
))
_COMPOUNDS = {
    "SiO2": ("Silicon dioxide", "二氧化硅"),
    "Fe2O3": ("Iron(III) oxide", "三氧化二铁"),
    "Fe3O4": ("Iron(II,III) oxide", "四氧化三铁"),
    "TiO2": ("Titanium dioxide", "二氧化钛"),
    "Al2O3": ("Aluminium oxide", "氧化铝"),
    "LiFePO4": ("Lithium iron phosphate", "磷酸铁锂"),
    "LiCoO2": ("Lithium cobalt oxide", "钴酸锂"),
    "NaCl": ("Sodium chloride", "氯化钠"),
    "MoS2": ("Molybdenum disulfide", "二硫化钼"),
    "GaAs": ("Gallium arsenide", "砷化镓"),
    "ZnO": ("Zinc oxide", "氧化锌"),
    "CuO": ("Copper(II) oxide", "氧化铜"),
    "Cu2O": ("Copper(I) oxide", "氧化亚铜"),
    "SrTiO3": ("Strontium titanate", "钛酸锶"),
    "BaTiO3": ("Barium titanate", "钛酸钡"),
    "SiC": ("Silicon carbide", "碳化硅"),
    "GaN": ("Gallium nitride", "氮化镓"),
    "BN": ("Boron nitride", "氮化硼"),
}


def _inspect(record, cancel):
    return inspect_structure(record.atoms, record.group_symbol, record.group_number)


def _table(labels: list[str]) -> QTableWidget:
    table = QTableWidget(0, len(labels))
    table.setHorizontalHeaderLabels(labels)
    table.setEditTriggers(QAbstractItemView.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectRows)
    table.setSelectionMode(QAbstractItemView.SingleSelection)
    table.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
    table.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
    table.setAlternatingRowColors(True)
    table.verticalHeader().hide()
    table.verticalHeader().setDefaultSectionSize(30)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
    return table


def _cell(text, *, numeric=False) -> QTableWidgetItem:
    cell = QTableWidgetItem(text)
    cell.setToolTip(text)
    if numeric:
        cell.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
    return cell


def _energy(value: float | None) -> str:
    return "—" if value is None else f"{value:.4f}"


def _reference_hull(record: Material) -> float | None:
    """Only compare like-for-like methods within a search result."""
    return next((x.hull for x in record.thermo
                 if x.method in ("GGA/GGA+U/r²SCAN", "MP Summary")), None)


class MaterialsProjectDialog(QDialog):
    """Search, inspect and confirm a single structure. Cache only this session."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Materials Project")
        self.resize(1180, 770)
        self._search_task = LatestTask(self)
        self._search_task.completed.connect(self._received)
        self._preview_task = LatestTask(self)
        self._preview_task.completed.connect(self._inspected)
        self._delay = QTimer(self)
        self._delay.setSingleShot(True)
        self._delay.timeout.connect(self._prepare)
        self._pages: OrderedDict = OrderedDict()
        self._page: SearchPage | None = None
        self._query = ""
        self._pending = ("", 0)
        self._key = ""
        self._selection: Material | None = None
        self._visible: list[Material] = []
        self.material: Material | None = None
        self.save_copy = False
        self._build()
        self._clear_page()
        self._query_edit.setFocus()

    def _build(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)
        title = QHBoxLayout()
        title.addWidget(strong(plain("Materials Project"), 5))
        self._mode = plain(self.tr("Public · OPTIMADE"), role="badge")
        title.addWidget(self._mode)
        title.addStretch()
        self._access = QPushButton(self.tr("Use API key…"))
        self._access.clicked.connect(self._change_access)
        bind_icon(self._access, "lock")
        title.addWidget(self._access)
        layout.addLayout(title)

        query_row = QHBoxLayout()
        self._query_edit = QLineEdit()
        self._query_edit.setPlaceholderText(self.tr("Enter a formula or MP ID, e.g. TiO2 or mp-149"))
        self._query_edit.setClearButtonEnabled(True)
        self._query_edit.setMaxLength(100)
        self._query_edit.returnPressed.connect(self._submit)
        query_row.addWidget(self._query_edit, 1)
        self._search_btn = QPushButton(self.tr("Search"))
        self._search_btn.setObjectName("runLocal")
        bind_icon(self._search_btn, "search", "inverse")
        self._search_btn.clicked.connect(self._submit)
        query_row.addWidget(self._search_btn)
        self._cancel_search = QPushButton(self.tr("Cancel search"))
        self._cancel_search.clicked.connect(self._cancel)
        query_row.addWidget(self._cancel_search)
        layout.addLayout(query_row)

        self._shortcuts = QWidget()
        samples = QHBoxLayout(self._shortcuts)
        samples.setContentsMargins(0, 0, 0, 0)
        samples.addWidget(plain(self.tr("Try"), role="muted"))
        self._queries = []
        for text in ("mp-149", "SiO2", "TiO2", "Fe2O3", "LiFePO4"):
            button = QPushButton(text)
            button.setProperty("role", "subtle")
            button.clicked.connect(lambda checked=False, q=text: self._example(q))
            self._queries.append(button)
            samples.addWidget(button)
        samples.addStretch()
        samples.addWidget(plain(self.tr("Local structures are never uploaded."), role="muted"))
        layout.addWidget(self._shortcuts)

        self._body = QStackedWidget()
        layout.addWidget(self._body, 1)
        self._body.addWidget(self._build_prompt())
        results = QWidget()
        self._body.addWidget(results)
        body = QHBoxLayout(results)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(14)
        left = QWidget()
        left.setMinimumWidth(307)
        left.setMaximumWidth(390)
        column = QVBoxLayout(left)
        column.setContentsMargins(0, 0, 0, 0)
        self._results = _table([self.tr("Formula"), "MP ID", self.tr("Sites"), "E hull"])
        for col in (1, 2, 3):
            self._results.horizontalHeader().setSectionResizeMode(col, QHeaderView.ResizeToContents)
        self._results.horizontalHeaderItem(3).setToolTip(self.tr(
            "Energy above hull in eV/atom. Public results use the GGA/GGA+U/r²SCAN reference only."))
        self._results.currentCellChanged.connect(self._select)
        column.addWidget(self._results, 1)
        self._sort = QCheckBox(self.tr("Sort this page by energy above hull"))
        self._sort.toggled.connect(self._populate)
        column.addWidget(self._sort)
        pages = QHBoxLayout()
        self._back = QPushButton(self.tr("Previous"))
        self._next = QPushButton(self.tr("Next"))
        self._back.clicked.connect(lambda: self._load_page(self._query, self._page.offset - PAGE_SIZE))
        self._next.clicked.connect(lambda: self._load_page(self._query, self._page.offset + PAGE_SIZE))
        self._page_label = plain(role="muted")
        self._page_label.setAlignment(Qt.AlignCenter)
        pages.addWidget(self._back)
        pages.addWidget(self._page_label, 1)
        pages.addWidget(self._next)
        column.addLayout(pages)
        body.addWidget(left, 3)
        right = QVBoxLayout()
        right.setSpacing(8)
        self._preview = StructurePreview()
        right.addWidget(self._preview, 1)
        self._thermo_panel = QFrame()
        energy_layout = QVBoxLayout(self._thermo_panel)
        energy_layout.setContentsMargins(0, 0, 0, 0)
        energy_layout.setSpacing(5)
        caption = QHBoxLayout()
        caption.addWidget(strong(plain(self.tr("Thermodynamics · eV/atom"))))
        caption.addStretch()
        self._source = plain(role="muted")
        caption.addWidget(self._source)
        energy_layout.addLayout(caption)
        self._energies = _table([self.tr("Method"), self.tr("Formation energy"),
                                 self.tr("Energy above hull")])
        self._energies.setSelectionMode(QAbstractItemView.NoSelection)
        self._energies.verticalHeader().setDefaultSectionSize(25)
        energy_layout.addWidget(self._energies)
        right.addWidget(self._thermo_panel)
        body.addLayout(right, 7)
        footer = QHBoxLayout()
        self._message = plain(role="muted", wrap=True)
        self._message.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        footer.addWidget(self._message, 1)
        self._detail = QPushButton(self.tr("View on MP"))
        self._detail.clicked.connect(self._open_site)
        bind_icon(self._detail, "external")
        footer.addWidget(self._detail)
        close = QPushButton(self.tr("Close"))
        close.clicked.connect(self.reject)
        footer.addWidget(close)
        self._save = QPushButton(self.tr("Save CIF and Open…"))
        self._save.clicked.connect(lambda: self._use(True))
        bind_icon(self._save, "save")
        footer.addWidget(self._save)
        self._open = QPushButton(self.tr("Import Structure"))
        self._open.setObjectName("runLocal")
        self._open.clicked.connect(lambda: self._use(False))
        bind_icon(self._open, "cell", "inverse")
        footer.addWidget(self._open)
        layout.addLayout(footer)
        for button in self.findChildren(QPushButton):
            button.setAutoDefault(False)

    def _build_prompt(self):
        scene = QFrame()
        scene.setObjectName("libraryCard")
        layout = QVBoxLayout(scene)
        layout.setContentsMargins(26, 20, 26, 20)
        layout.setSpacing(14)
        layout.addStretch(2)
        self._symbol = plain()
        self._headline = strong(plain(wrap=True), 7)
        self._instructions = plain(role="muted", wrap=True)
        for label in (self._symbol, self._headline, self._instructions):
            label.setAlignment(Qt.AlignCenter)
            layout.addWidget(label)
        self._progress = QProgressBar()
        self._progress.setRange(0, 0)
        self._progress.setTextVisible(False)
        self._progress.setFixedSize(240, 5)
        layout.addWidget(self._progress, 0, Qt.AlignHCenter)
        self._starters = QWidget()
        choices = QHBoxLayout(self._starters)
        choices.setSpacing(12)
        for query, label in (("mp-149", self.tr("Silicon · mp-149")),
                             ("TiO2", self.tr("Titanium dioxide · TiO₂")),
                             ("LiFePO4", self.tr("Lithium iron phosphate · LiFePO₄"))):
            button = QPushButton(label)
            bind_icon(button, "cell" if query.startswith("mp-") else "search", "accent")
            button.clicked.connect(lambda checked=False, q=query: self._example(q))
            choices.addWidget(button)
        layout.addWidget(self._starters, 0, Qt.AlignHCenter)
        self._retry = QPushButton(self.tr("Retry search"))
        bind_icon(self._retry, "reset", "accent")
        self._retry.clicked.connect(self._submit)
        layout.addWidget(self._retry, 0, Qt.AlignHCenter)
        layout.addStretch(3)
        notice = plain(self.tr("Search sends your formula or MP ID. Local structures stay on this device."),
                       role="muted", wrap=True)
        notice.setAlignment(Qt.AlignCenter)
        layout.addWidget(notice)
        return scene

    def _show_results(self, visible: bool):
        self._body.setCurrentIndex(int(visible))
        self._shortcuts.setVisible(visible)
        for button in (self._detail, self._save, self._open):
            button.setVisible(visible)

    def _prompt(self, title: str, message: str, *, busy=False, error=False, retry=False):
        self._show_results(False)
        self._symbol.setPixmap(icon("error" if error else "database",
                                    "danger" if error else "accent").pixmap(54))
        self._headline.setText(title)
        self._instructions.setText(message)
        self._progress.setVisible(busy)
        self._retry.setVisible(retry)
        self._starters.setVisible(not (busy or retry))

    def _set_message(self, message: str, error=False) -> None:
        self._message.setText(message)
        self._message.setToolTip(message)
        self._message.setProperty("hintKind", "error" if error else "")
        self._message.style().unpolish(self._message)
        self._message.style().polish(self._message)

    def _change_access(self):
        if self._key:
            self._key = ""
        else:
            key = os.environ.get("MP_API_KEY", "").strip()
            if not valid_key(key):
                prompt = QDialog(self)
                prompt.setWindowTitle("Materials Project")
                prompt.resize(440, 154)
                form = QVBoxLayout(prompt)
                form.addWidget(plain(self.tr(
                    "Optional API key for extra properties. Kept only while this window is open."),
                    wrap=True))
                password = QLineEdit()
                password.setEchoMode(QLineEdit.Password)
                password.setInputMethodHints(Qt.ImhSensitiveData | Qt.ImhNoPredictiveText)
                form.addWidget(password)
                get_key = QPushButton(self.tr("Get a key on the MP dashboard"))
                get_key.setAutoDefault(False)
                get_key.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(DASHBOARD)))
                controls = QHBoxLayout()
                controls.addWidget(get_key)
                controls.addStretch()
                cancel = QPushButton(self.tr("Cancel"))
                cancel.clicked.connect(prompt.reject)
                controls.addWidget(cancel)
                confirm = QPushButton(self.tr("Use key"))
                confirm.setDefault(True)
                confirm.clicked.connect(prompt.accept)
                controls.addWidget(confirm)
                form.addLayout(controls)
                accepted = prompt.exec()
                key = password.text().strip() if accepted else ""
                password.clear()
                prompt.deleteLater()
                if not accepted:
                    return
            if not valid_key(key):
                self._set_message(self.tr("Check the 32-character API key."), True)
                return
            self._key = key
        self._mode.setText(self.tr("MP Summary · private key") if self._key else
                           self.tr("Public · OPTIMADE"))
        self._access.setText(self.tr("Use public access") if self._key else
                             self.tr("Use API key…"))
        self._pages.clear()
        self._clear_page()

    def _busy(self, busy: bool):
        self._search_btn.setVisible(not busy)
        self._cancel_search.setVisible(busy)
        for widget in [self._access, self._query_edit, self._results, *self._queries]:
            widget.setEnabled(not busy)
        self._back.setEnabled(not busy and bool(self._page and self._page.offset))
        self._next.setEnabled(not busy and bool(self._page and self._page.more))
        self._sort.setEnabled(not busy and bool(self._page and len(self._page.results) > 1))

    def _can_import(self, value: bool):
        for button in (self._open, self._save, self._detail):
            button.setEnabled(value)

    def _clear_page(self):
        self._search_task.cancel()
        self._preview_task.cancel()
        self._delay.stop()
        self._page = self._selection = None
        self._visible = []
        self._can_import(False)
        self._busy(False)
        self._results.setRowCount(0)
        self._page_label.clear()
        self._thermo_panel.hide()
        self._preview.clear("")
        self._prompt(self.tr("Find a crystal structure"), self.tr(
            "Search by formula to compare structures, or enter an MP ID to view one material."))
        self._set_message(self.tr("Extra properties such as the band gap need a personal API key.")
                          if not self._key else self.tr("Ready to search MP Summary."))

    def _example(self, query: str):
        self._query_edit.setText(query)
        self._submit()

    def _submit(self):
        if self._query_edit.isEnabled():
            query = self._query_edit.text().strip()
            self._load_page(query, 0)

    def _load_page(self, query, offset):
        # Keep a working result and its camera when the next page is slow
        # or unavailable. A different search starts with a clean preview.
        paging = self._page is not None and query == self._query and offset != self._page.offset
        if not paging:
            self._clear_page()
            self._prompt(self.tr("Looking up structures…"),
                         self.tr("Contacting Materials Project…"), busy=True)
        self._pending = (query, offset)
        self._query_edit.setText(query)
        self._busy(True)
        self._can_import(False)
        self._set_message(self.tr("Contacting Materials Project…"))
        cached = self._pages.get(self._pending)
        if cached is not None:
            self._received(cached, "")
        else:
            self._search_task.start(partial(search, query, offset, self._key))

    def _cancel(self):
        if self._page:
            self._search_task.cancel()
            self._busy(False)
            self._can_import(bool(self._preview._data))
        else:
            self._clear_page()
        self._query_edit.setFocus()
        self._set_message(self.tr("Search cancelled."))

    def _received(self, page, error: str):
        if error or page is None:
            self._busy(False)
            self._query_edit.setFocus()
            message = self._error_text(error)
            self._set_message(message, True)
            if self._page:
                self._can_import(bool(self._preview._data))
            else:
                self._prompt(self.tr("Search unsuccessful"), message, error=True,
                             retry=error in ("network", "timeout", "service", "tls"))
            return
        if not page.results:
            self._busy(False)
            self._query_edit.setFocus()
            hint = self.tr("Try a reduced formula or a different MP ID.")
            if self._page:
                self._can_import(bool(self._preview._data))
                self._next.setEnabled(False)
            else:
                self._prompt(self.tr("No matching structures."), hint)
            self._set_message(self.tr("No matching structures."))
            return
        self._page = page
        self._query = self._pending[0]
        self._pages[self._pending] = page
        self._pages.move_to_end(self._pending)
        if len(self._pages) > 3:
            self._pages.popitem(last=False)
        self._busy(False)
        self._query_edit.setFocus()
        self._show_results(True)
        end = page.offset + len(page.results) + page.skipped
        count = f"{page.offset + 1}–{end}"
        if page.total is not None:
            count += f" / {page.total}"
        self._page_label.setText(count)
        self._populate()

    def _populate(self):
        if not self._page or not self._page.results:
            return
        records = list(self._page.results)
        if self._sort.isChecked():
            def key(entry):
                hull = _reference_hull(entry)
                return hull if hull is not None else float("inf")
            records.sort(key=key)
        self._visible = records
        self._results.setRowCount(0)
        self._results.setRowCount(len(records))
        for row, record in enumerate(records):
            self._results.setItem(row, 0, _cell(chemical_text(record.formula)))
            self._results.setItem(row, 1, _cell(record.material_id))
            self._results.setItem(row, 2, _cell(str(len(record.atoms)), numeric=True))
            self._results.setItem(row, 3, _cell(_energy(_reference_hull(record)), numeric=True))
        self._results.setCurrentCell(0, 0)

    def _select(self, row, column, *_):
        if 0 <= row < len(self._visible) and self._selection is self._visible[row]:
            return
        self._delay.stop()
        self._preview_task.cancel()
        self._can_import(False)
        self._selection = None
        self._thermo_panel.hide()
        if self._page and 0 <= row < len(self._visible):
            self._selection = self._visible[row]
            self._preview.clear(self.tr("Preparing preview…"))
            self._delay.start(75)

    def _prepare(self):
        if self._selection is not None:
            self._preview_task.start(partial(_inspect, self._selection))

    def _inspected(self, data, error):
        row = self._selection
        if not row or not data or error:
            self._preview.clear(self.tr("This structure cannot be previewed."))
            self._set_message(self._error_text("structure"), True)
            return
        properties = []
        if self._page.authenticated:
            gap = "—" if row.band_gap is None else f"{row.band_gap:.3f} eV"
            if row.metal:
                gap = self.tr("Metal")
            elif row.direct is not None and row.band_gap is not None:
                gap += self.tr(" · direct") if row.direct else self.tr(" · indirect")
            properties.append((self.tr("Band gap"), gap))
            if row.stable is not None:
                properties.append((self.tr("Stable"), self.tr("Yes") if row.stable else self.tr("No")))
            if row.magnetic_order:
                properties.append((self.tr("Magnetic order"), row.magnetic_order))
        self._preview.display(data, formula=row.formula, name=self._material_name(row),
                              source=row.material_id, remote_symmetry=bool(row.group_symbol),
                              extra=properties)
        self._energies.setRowCount(max(1, len(row.thermo)))
        self._energies.clearContents()
        if not row.thermo:
            for col in range(3):
                self._energies.setItem(0, col, _cell("—"))
        for i, method in enumerate(row.thermo):
            self._energies.setItem(i, 0, _cell(method.method))
            self._energies.setItem(i, 1, _cell(_energy(method.formation), numeric=True))
            self._energies.setItem(i, 2, _cell(_energy(method.hull), numeric=True))
        height = self._energies.horizontalHeader().sizeHint().height()
        self._energies.setFixedHeight(height + self._energies.rowCount() * 25 + 6)
        self._source.setText("Materials Project" + (f"  ·  {row.updated}" if row.updated else ""))
        self._thermo_panel.show()
        if not self._query_edit.isEnabled():
            return
        note = (self.tr("{} unsupported records skipped.").format(self._page.skipped)
                if self._page.skipped else
                self.tr("Preview only. Import keeps the original cell."))
        self._set_message(note)
        self._can_import(True)

    def _material_name(self, row: Material) -> str:
        symbols = set(row.atoms.get_chemical_symbols())
        if len(symbols) == 1:
            element = next(iter(symbols))
            if AppConfig().language == "zh":
                zh = _ELEMENTS_ZH.get(element)
                if zh:
                    return zh + self.tr(" · element")
            return atomic_names[atomic_numbers[element]] + self.tr(" · element")
        names = _COMPOUNDS.get(row.formula)
        if names:
            return names[int(AppConfig().language == "zh")]
        return self.tr("{}-element compound").format(len(symbols)) + "  ·  " + "–".join(sorted(symbols))

    def _open_site(self):
        if self._selection:
            QDesktopServices.openUrl(QUrl(MATERIAL_URL + self._selection.material_id))

    def _use(self, save: bool):
        if self._selection and self._open.isEnabled():
            self.material = self._selection
            self.save_copy = save
            self.accept()

    def done(self, result):
        self._delay.stop()
        self._search_task.cancel()
        self._preview_task.cancel()
        self._key = ""
        self._pages.clear()
        self._page = self._selection = None
        self._visible = []
        super().done(result)

    def _error_text(self, code):
        return {
            "query": self.tr("Use a formula such as Fe2O3 or an ID such as mp-149."),
            "auth": self.tr("The MP API key was rejected. Check it or switch to public access."),
            "network": self.tr("Cannot reach MP. Check the network or proxy, then retry."),
            "tls": self.tr("Secure connection failed. Check the network and certificate settings."),
            "timeout": self.tr("The request timed out. Try again."),
            "forbidden": self.tr("Public access was denied by the service."),
            "limit": self.tr("Request limit reached. Wait before trying again."),
            "size": self.tr("Response too large. Search for one MP ID."),
            "missing": self.tr("MP did not find this material."),
            "structure": self.tr("Missing, invalid or disordered structures cannot be imported."),
        }.get(code, self.tr("MP did not return usable data. Please retry."))
