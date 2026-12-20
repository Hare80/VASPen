"""Application wiring for independent sample and MP entry points."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import QObject, QIODevice, QSaveFile
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QFileDialog, QMessageBox

from vaspen.core.examples import examples_dir
from vaspen.ui.icons import bind_icon

if TYPE_CHECKING:
    from vaspen.ui.main_window import MainWindow


class LibraryActions(QObject):
    """Load dialog modules on demand, and adopt a structure only on confirmation."""

    def __init__(self, window: MainWindow):
        super().__init__(window)
        self.window = window
        self.examples = QAction(self)
        self.materials = QAction(self)
        bind_icon(self.examples, "examples", "accent")
        bind_icon(self.materials, "database", "accent")
        self.examples.triggered.connect(self.open_examples)
        self.materials.triggered.connect(self.open_materials)
        self.retranslate()

    def retranslate(self):
        self.examples.setText(self.tr("Example Library…"))
        self.examples.setToolTip(self.tr("Browse offline structures and NEB examples"))
        self.materials.setText("Materials Project…")
        self.materials.setToolTip(self.tr("Search Materials Project by formula or material ID"))

    def _confirm(self) -> bool:
        w = self.window
        if not (w._structure.is_dirty or w._surface_dialog or w._generate_dialog):
            return True
        return QMessageBox.question(
            w, self.tr("Replace current structure?"),
            self.tr("Opening this structure will discard unsaved edits and close the current preview. Continue?"),
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes

    def _adopt(self, atoms, path=None, *, material_id=""):
        w = self.window
        for preview in (w._generate_dialog, w._surface_dialog):
            if preview is not None:
                preview.close()
        w._structure.load_atoms(atoms.copy(), path, imported_id=material_id)
        if path is not None:
            w._config.add_recent_file(str(path))
            if not self.is_example(path):
                w._config.last_directory = str(Path(path).parent)
            w._update_recent_ui()
        if material_id:
            w._set_status(self.tr("Imported from Materials Project · {}").format(material_id))
        else:
            w._set_status(self.tr("Opened example · {}").format(Path(path).name))

    @staticmethod
    def is_example(path: str | Path) -> bool:
        return Path(path).resolve().is_relative_to(examples_dir().resolve())

    def open_examples(self):
        from vaspen.ui.examples_dialog import ExamplesDialog

        dlg = ExamplesDialog(self.window)
        try:
            if not dlg.exec() or dlg.inspection is None or not self._confirm():
                return
            if dlg.final_path is None:
                self._adopt(dlg.inspection.atoms, dlg.path)
            else:
                # Previewing the final frame must not swap the NEB endpoints.
                from vaspen.core.file_io import FileIO
                initial = FileIO.read(dlg.path)
                self._adopt(initial, dlg.path)
                self.window._on_generate_all()
                editor = self.window._generate_dialog
                if editor is not None:
                    editor.prepare_neb_example(dlg.final_path)
        except (OSError, ValueError):
            QMessageBox.warning(self.window, self.tr("Example Library…"),
                                self.tr("This example could not be opened."))
        finally:
            dlg.deleteLater()

    def open_materials(self):
        from vaspen.ui.materials_project_dialog import MaterialsProjectDialog

        dlg = MaterialsProjectDialog(self.window)
        try:
            if not dlg.exec() or not dlg.material or not self._confirm():
                return
            entry = dlg.material
            path = None
            if dlg.save_copy:
                path = self._save_cif(entry)
                if path is None:
                    return
            self._adopt(entry.atoms, path, material_id=entry.material_id)
        except (OSError, ValueError, RuntimeError):
            QMessageBox.warning(self.window, "Materials Project",
                                self.tr("Could not save or open the structure. Check the destination."))
        finally:
            dlg.deleteLater()

    def _save_cif(self, entry) -> Path | None:
        """Write only the selected structure and attribution under a verified ID."""
        from ase.io import write
        from vaspen.core.materials_project import MATERIAL_URL, valid_id

        if not valid_id(entry.material_id):
            raise ValueError("Invalid material ID")
        folder = QFileDialog.getExistingDirectory(
            self.window, self.tr("Choose a folder for {}.cif").format(entry.material_id),
            self.window._config.last_directory)
        if not folder:
            return None
        path = Path(folder) / f"{entry.material_id}.cif"
        if path.is_symlink():
            raise ValueError("Linked destination")
        if path.exists() and QMessageBox.question(
            self.window, self.tr("Replace file?"), self.tr("{} already exists. Replace it?").format(path.name),
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return None
        if not self.window._can_save_structure(str(path)):
            return None
        data = BytesIO()
        data.write(f"# Materials Project {entry.material_id}  {MATERIAL_URL}{entry.material_id}\n".encode())
        write(data, entry.atoms, format="cif")
        raw = data.getvalue()
        target = QSaveFile(str(path))
        if not target.open(QIODevice.WriteOnly) or target.write(raw) != len(raw) or not target.commit():
            raise OSError("CIF write failed")
        return path
