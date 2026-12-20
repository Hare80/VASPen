"""Review one local VASP launch without changing the default run settings."""

from __future__ import annotations

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from vaspen.core import runner
from vaspen.core.project import Project
from vaspen.ui.menu_button import MenuButton
from vaspen.utils.config import AppConfig

_OUTPUTS = {
    runner.STDOUT_NAME, "OUTCAR", "OSZICAR", "CONTCAR", "vasprun.xml",
    "WAVECAR", "CHGCAR", "CHG", "EIGENVAL", "DOSCAR", "IBZKPT",
    "XDATCAR", "PROCAR", "vaspout.h5",
}


class LocalRunDialog(QDialog):
    """Check the run directory and expose the reviewed command on acceptance."""

    def __init__(self, project: Project, run_id: str, config: AppConfig,
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._run_dir = project.run_dir(run_id)
        self._requested_ranks = config.vasp_nproc
        self.setWindowTitle(self.tr("Run Locally"))
        self.setMinimumWidth(470)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 16)
        layout.setSpacing(12)

        title = self._label(f"{run_id}   ·   {project.name}")
        font = title.font()
        font.setBold(True)
        font.setPointSizeF(font.pointSizeF() * 1.25)
        title.setFont(font)
        layout.addWidget(title)
        directory = self._label(str(self._run_dir))
        directory.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        directory.setAccessibleName(self.tr("Working directory"))
        layout.addWidget(directory)

        form = QGridLayout()
        form.setSpacing(10)
        form.setColumnStretch(1, 1)
        layout.addLayout(form)
        self._home = QLineEdit(config.vasp_home)
        self._home.setPlaceholderText(self.tr("Folder containing bin/"))
        browse = QPushButton(self.tr("Browse…"))
        browse.setAutoDefault(False)
        browse.clicked.connect(self._browse)
        form.addWidget(QLabel(self.tr("VASP folder")), 0, 0)
        form.addWidget(self._home, 0, 1, 1, 2)
        form.addWidget(browse, 0, 3)

        self._variant = MenuButton()
        self._variant.addItems(runner.EXECUTABLES)
        self._variant.setCurrentText(config.vasp_executable)
        self._variant.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._ranks = QSpinBox()
        self._ranks.setRange(1, 256)
        self._ranks.setValue(self._requested_ranks)
        form.addWidget(QLabel(self.tr("Executable")), 1, 0)
        form.addWidget(self._variant, 1, 1)
        form.addWidget(QLabel(self.tr("MPI ranks")), 1, 2, Qt.AlignmentFlag.AlignRight)
        form.addWidget(self._ranks, 1, 3)

        divider = QFrame()
        divider.setFrameShape(QFrame.Shape.HLine)
        form.addWidget(divider, 2, 0, 1, 4)
        self._mode = self._label()
        self._inputs = self._label()
        self._output = self._label()
        for row, (name, value) in enumerate((
            (self.tr("Launch"), self._mode),
            (self.tr("Inputs"), self._inputs),
            (self.tr("Output"), self._output),
        ), start=3):
            form.addWidget(QLabel(name), row, 0, Qt.AlignmentFlag.AlignTop)
            form.addWidget(value, row, 1, 1, 3)

        layout.addStretch()
        # QDialogButtonBox would automatically make the first accept button
        # the default on show, even on reruns that can overwrite outputs.
        buttons = QHBoxLayout()
        self._retry = QPushButton(self.tr("Check again"))
        self._retry.setAutoDefault(False)
        self._retry.clicked.connect(self._refresh)
        buttons.addWidget(self._retry)
        buttons.addStretch()
        self._submit = QPushButton()
        self._submit.setObjectName("runLocal")
        self._submit.clicked.connect(self.accept)
        buttons.addWidget(self._submit)
        cancel = QPushButton(self.tr("Cancel"))
        cancel.setAutoDefault(False)
        cancel.clicked.connect(self.reject)
        buttons.addWidget(cancel)
        layout.addLayout(buttons)
        self._home.textChanged.connect(self._check_command)
        self._variant.currentIndexChanged.connect(self._check_command)
        self._ranks.valueChanged.connect(self._on_ranks_changed)
        self._refresh()
        self.resize(510, self.minimumHeight())

    @staticmethod
    def _label(text: str = "") -> QLabel:
        label = QLabel(text)
        label.setTextFormat(Qt.TextFormat.PlainText)
        label.setWordWrap(True)
        label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        return label

    @staticmethod
    def _notice(label: QLabel, text: str, kind: str = "") -> None:
        label.setText(text)
        if label.property("hintKind") != kind:
            label.setProperty("hintKind", kind)
            label.style().unpolish(label)
            label.style().polish(label)

    def _browse(self) -> None:
        selected = QFileDialog.getExistingDirectory(
            self, self.tr("Choose the VASP installation folder"), self._home.text())
        if selected:
            self._home.setText(selected)

    def _on_ranks_changed(self, value: int) -> None:
        self._requested_ranks = value
        self._check_command()

    def _check_command(self) -> None:
        self.vasp_home = self._home.text().strip()
        self.executable = self._variant.currentText()
        self.command: list[str] = []
        if self.vasp_home:
            try:
                self.command = runner.build_command(
                    self.vasp_home, self.executable, self._requested_ranks)
            except (OSError, ValueError):
                self._notice(self._mode, self.tr(
                    "Cannot find bin/{}. Check the folder or executable."
                ).format(self.executable), "error")
        else:
            self._notice(self._mode, self.tr("Choose your VASP folder to continue."))

        serial = len(self.command) == 1
        self.nproc = 1 if serial else self._requested_ranks
        with QSignalBlocker(self._ranks):
            self._ranks.setValue(self.nproc)
            self._ranks.setEnabled(not serial)
        if serial:
            self._notice(self._mode, self.tr(
                "Serial · 1 process (mpiexec not found in bin/)"), "warn")
        elif self.command:
            self._notice(self._mode, self.tr("MPI · 1 rank") if self.nproc == 1
                         else self.tr("MPI · {} ranks").format(self.nproc))
        self._submit.setEnabled(bool(self.command) and not self._missing)
        self._retry.setVisible(bool(self._missing or (self.vasp_home and not self.command)))
        # A recheck can add several lines, especially for incomplete NEB runs.
        self.layout().activate()
        self.setMinimumHeight(self.heightForWidth(self.minimumWidth()))

    def _refresh(self) -> None:
        self._missing = runner.missing_inputs(self._run_dir)
        if self._missing:
            self._notice(self._inputs, self.tr("Missing or empty: {}")
                         .format(", ".join(self._missing)), "error")
        else:
            self._notice(self._inputs, self.tr("All required files found"))

        # Include NEB image folders. Only the names are relevant here.
        self._overwrite = any(path.name in _OUTPUTS and path.is_file()
                              for path in self._run_dir.rglob("*"))
        if self._overwrite:
            self._notice(self._output, self.tr(
                "Previous output found. Running again replaces vasp.out "
                "and may overwrite other results."), "warn")
            self._submit.setText(self.tr("Run again"))
        else:
            self._notice(self._output, self.tr("Live log in vasp.out"))
            self._submit.setText(self.tr("Start calculation"))
        self._submit.setDefault(not self._overwrite)
        self._submit.setAutoDefault(not self._overwrite)
        self._check_command()

    def accept(self) -> None:
        """Recheck before launch in case files changed while the dialog was up."""
        previous = self.command, self._overwrite
        self._refresh()
        if self._submit.isEnabled() and previous == (self.command, self._overwrite):
            super().accept()
