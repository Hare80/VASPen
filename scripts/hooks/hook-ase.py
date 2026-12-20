"""Include ASE's runtime tables without bundling its test structures."""

from PyInstaller.utils.hooks import collect_data_files

datas = collect_data_files("ase", excludes=["test", "tests"])
