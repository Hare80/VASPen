# VASPen

A desktop application for crystal structure editing, VASP input preparation and local calculations. Developed by **Hare80**. The interface and manuals are available in English and Simplified Chinese.

[中文用户手册](docs/user-guide-zh.md) · [English user guide](docs/user-guide-en.md) · [Release notes](CHANGELOG.md) · [Windows releases](https://github.com/Hare80/VASPen/releases)

![VASPen 0.5.1 with the bundled diamond structure in the dark theme](docs/media/workspace-en.png)

## Get started

**Windows** — Extract the entire Windows x64 ZIP to a writable folder and launch `VASPen.exe`. Keep the executable and `_internal/` together. Open **Help → User Guide** or press F1 for an illustrated offline manual. Before replacing an older installation, let active jobs finish and close that version. An additional launch normally activates the existing window.

**中文快速开始**　完整解压，双击 `VASPen.exe`。在首页点 **示例库** 试用[离线练习](examples/README.zh-CN.md)，或点 **Materials Project** 输入 `mp-149` 预览硅，默认无需密钥。打开结构后点 **新建任务**。选择 **项目任务** 可以在本机计算，选择 **仅导出文件** 可以直接保存输入。每个页签右上角还能单独保存当前文件。按 F1 打开中文图文手册。

**From source** — Use Python 3.11 or later and an OpenGL 3.3 capable driver. Windows and Linux share the same application code.

```bash
git clone https://github.com/Hare80/VASPen.git
cd VASPen
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# Linux
# source .venv/bin/activate
python -m pip install -e .
python -m vaspen.main
```

## Prepare and run a calculation

1. Choose **New Calculation…** on the welcome page, toolbar or Project panel. Open a structure if prompted. Try `examples/01-basics/C_diamond.vasp`.
2. Set the calculation type. Inspect POSCAR, INCAR, KPOINTS and POTCAR in the same window. Use the button on the active tab to save just that file.
3. Choose **Files only** to export a set, or **Project run** to save a named calculation. Open or create a project from the same window. The suggested name follows the task type and structure until you edit it.
4. **Create Run** saves the inputs for later. **Create and Run Locally…** also shows a launch review. Select the VASP installation folder containing `bin/`, executable and MPI rank count. Confirm the working directory before clicking **Start calculation**.
5. **Local Calculations** shows the current process, elapsed time, latest log lines and stop controls. Keep the launching session open for status updates. An exit code of zero records `done`. Check the calculation outputs separately for convergence.

![Reviewing the input files, destination and run name](docs/media/calculation-en.png)

VASP and its pseudopotential library are separate, user-supplied installations. Set the library location in **Edit → Preferences**. Without one, exporting a set skips POTCAR. An example library layout is `potentials/potpaw_PBE.64/C/POTCAR`. Select `potentials/` as the root in that example.

The launcher looks for `vasp_std`, `vasp_gam` or `vasp_ncl` in the configured `bin/` directory. On Windows, these names have an `.exe` suffix. A bundled `mpiexec` enables MPI launch. Without it, the review reports serial execution. Running again replaces `vasp.out` and can overwrite other results.

## Offline examples

Choose **Examples** on the welcome page or **File → Example Library…**. The [20 guided exercises](examples/README.md) cover crystals, surfaces, molecules, disorder and NEB. Preview a structure before opening it. **Prepare NEB…** loads both endpoints. This library works offline.

## Materials Project

Choose **Materials Project** on the welcome page or in the File menu. Search by formula such as `TiO2` or by ID such as [mp-149](https://next-gen.materialsproject.org/materials/mp-149). Inspect the 3D cell, symmetry, lattice and available energies. **Save CIF and Open…** saves a local copy for your project. **Import Structure** opens an unsaved model.

![Silicon from Materials Project entry mp-149](docs/media/mp-en.png)

The [public OPTIMADE service](https://www.optimade.org/providers-dashboard/providers/mp.html) works without a key. Queries send the requested formula or ID, filters and pagination parameters. Local files and paths stay on your machine. For additional properties, select **Use API key…** and supply a personal [MP API key](https://docs.materialsproject.org/downloading-data/using-the-api/getting-started) or set `MP_API_KEY` locally. VASPen does not store the key in settings, logs or projects. See [section 16](docs/user-guide-en.md#16-examples-and-materials-project) for methods, privacy and attribution.

## Working with structures

- **Structure → Wrap Atoms into Cell** moves out-of-cell atoms along periodic directions. **Molecule in a Box** previews box dimensions and per-face margins. **Re-box Slab** sets the total gap normal to a film while preserving the in-plane cell and site properties.
- **Cleave Surface** uses Miller indices of the parent crystal. The Cu(111) exercise includes a paired parent. For an external film, choose the original bulk before changing faces. See [surface preparation](docs/user-guide-en.md#8-cleave-a-surface).
- Open CIF, POSCAR, CONTCAR, XYZ, XSF, PDB and other [supported formats](docs/user-guide-en.md#15-supported-formats). Rotate and inspect structures in the native OpenGL viewport.
- Edit atoms, lattice vectors, constraints and magnetic moments. Build supercells, cleave surfaces, adjust vacuum and inspect symmetry.
- Prepare NEB images with linear or IDPP interpolation, inspect individual frames and export VASP image directories. The [examples](examples/README.md) include endpoint pairs.
- Store calculations as ordinary folders with `project.json`, `structures/` and `runs/`. Each run has its own input files and `run.json` provenance card.

## Optional MCP server

Install `python -m pip install -e ".[mcp]"`, then run `vaspen-mcp --selftest`. A Windows build made with `--with-mcp` includes `VASPen/vaspen-mcp/vaspen-mcp.exe`. Use the following stdio configuration if the command is on PATH. Otherwise, substitute the executable location in your own client settings.

```json
{
  "mcpServers": {
    "vaspen": {
      "command": "vaspen-mcp",
      "args": []
    }
  }
}
```

The server can manage structures and projects, prepare inputs and submit local runs. A connected live bridge operates on the application's current session. A standalone server owns its own session and jobs. Review the live bridge and `run_python` permissions in Preferences before connecting a client. See [manual section 19](docs/user-guide-en.md#19-mcp-server).

## Development and packaging

```bash
python -m pip install -e ".[dev,mcp,deploy]"
python -m pytest -q
python scripts/sync_en_ts.py
pyside6-lrelease vaspen/resources/i18n/vaspen_zh.ts vaspen/resources/i18n/vaspen_en.ts
python scripts/build.py --with-mcp
```

See [DEVELOPMENT.md](DEVELOPMENT.md) for the application architecture, test conventions and release checklist. Build Windows packages from a Git checkout. The builder verifies runtime assets, takes public examples from committed files and compiles the Markdown guides into offline HTML.

Keep calculation projects, logs, personal configuration and pseudopotentials outside the repository. Use public or synthetic structures for issue reports and documentation screenshots. Review the archive and commit history before publishing.

## License

VASPen is released under the [MIT License](LICENSE). The application uses PySide6, Qt OpenGL, ASE, pymatgen, spglib, NumPy and SciPy. Their respective licenses apply.
