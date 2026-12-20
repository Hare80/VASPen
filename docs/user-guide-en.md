# VASPen User Guide

**Version 0.5.2** · [中文](user-guide-zh.md) · [Project home](https://github.com/Hare80/VASPen)

## 1. Introduction

Use VASPen to inspect and edit atomic structures, prepare VASP inputs and run calculations on your computer. Start with the diamond example in section 4. Section 13 covers file export and section 18 covers local execution.

| Goal | Where to start |
| --- | --- |
| Open a structure | Click **Browse** on the welcome page or drop the file onto the window |
| Try a bundled structure | Click **Examples** on the welcome page and select an exercise |
| Search the database | Click **Materials Project** and enter a formula or an MP ID |
| Prepare a calculation | Click **New Calculation…** on the welcome page, main toolbar or Project panel |
| Save one file | Go to the relevant tab and click its **Save** button, for example **Save INCAR…** |
| Export the input set | Choose **Files only**, check the output folder and click **Export Files** |
| Prepare a run for later | Choose **Project run** and click **Create Run** |
| Run now | Click **Create and Run Locally…**, review the settings and click **Start calculation** |
| Find an active job | Click the running count in the status bar or use **View → Local Calculations** |

## 2. System Requirements

- Windows 10 or 11, 64-bit. Allow at least 1 GB for the application and unpacking, plus space for your calculation outputs.
- A graphics driver supporting OpenGL 3.3. The Windows distribution includes its own runtime.
- Source installations require Python 3.11 or later. See `README.md` for dependencies and installation commands. Linux users should run from source.
- You can model structures and prepare POSCAR, INCAR and KPOINTS without VASP. To generate POTCAR, supply your own pseudopotential library. Local execution requires a working VASP installation. Both are distributed separately from VASPen.

## 3. Download & Run

1. Obtain the appropriate Windows ZIP from [GitHub Releases](https://github.com/Hare80/VASPen/releases) or use a local build.
2. Extract the entire `VASPen/` folder. Keep `VASPen.exe`, `_internal/`, `docs/` and `examples/` together. Create a shortcut if you want to launch the program from your desktop.
3. Double-click `VASPen.exe`. The startup window shows the current loading phase and closes automatically when the workspace is ready.
4. Check the version under **Help → About VASPen**. **Help → User Guide** or F1 opens the local guide in the interface language. You can also open `docs/user-guide-en.html` directly.

Before upgrading, wait for your jobs to finish and close the previous version. Extract the new version to a fresh folder. An additional launch normally brings the existing window forward. If you see an older interface, check the version first. Windows builds are unsigned. Verify the source and compare any checksum supplied with the release.

![The welcome page with Examples, Materials Project and New Calculation](media/home-en.png)

## 4. Quick Start

Try the bundled `C_diamond.vasp` structure. Use a new folder outside the application directory for the project.

1. Click **New Project** on the welcome page. Choose an empty folder and name the project `Diamond`.
2. Choose **File → Example Library… → Getting started → Diamond**, click **Open Example**, then click **New Calculation…**. You can also open `examples/01-basics/C_diamond.vasp` directly. If you start a calculation without a structure, a file picker opens first.
3. Keep **SCF (Static)**. The suggested name is `scf-C_diamond`. The first run will go into `runs/001-scf-c-diamond`. Edit the name or use the curved arrow to restore the suggestion.
4. Review POSCAR, INCAR, KPOINTS and POTCAR. If you have no library yet, you can save the other three inputs. The launch review will identify the missing POTCAR.
5. Click **Create Run**. The Project panel selects the new run. Expand the row and double-click a file to inspect it.
6. To calculate locally, select the run and click **Run Locally…**. Review the installation folder, executable and MPI rank count, then click **Start calculation**. See section 18 for details.

If you just need the files, select **Files only** in step 3 and choose a destination. Switching destinations preserves the current edits.

## 5. Interface Tour

![The diamond structure in the editor with project, measurement and property panels](media/workspace-en.png)

### Menus

| Menu | Common actions |
| --- | --- |
| File | New structure, open, Example Library, Materials Project, save, save as, export POSCAR, projects and recent items |
| Edit | Undo, redo, atom selection, freezing, bond orders, bond detection and preferences |
| View | Reset view, display style, unit cell, atom labels, display options, language and panels |
| Structure | Edit lattice, build a supercell, inspect symmetry, wrap atoms, box a molecule, cleave a surface or adjust slab vacuum |
| Calculate | Create a calculation, run locally, show Local Calculations and access the INCAR, KPOINTS and POTCAR tabs |
| Help | Local guide, application version and Qt information |

Use Ctrl+O to open a structure, Ctrl+Shift+O to open a project, Ctrl+S to save, Ctrl+Shift+S to save as, Ctrl+Z to undo and Ctrl+Y to redo.

### Toolbars

The main toolbar provides file operations, calculation setup, local execution, surface and supercell tools, view reset and preferences. Hover over an editing icon above the 3D view for its name and instructions. The tools wrap onto a second row in a narrow window.

### Docks and status bar

- **Structure** shows the unit cell and atom table. Selection is shared with the 3D view. Trailing zeros are hidden in the table. Hover over a coordinate to see six decimal places.
- **Project** lists structures, runs and files. **Properties** lets you edit the selected atom's element, position, constraints and initial magnetic moment. **Measurements** lists distances, angles and dihedrals.
- The status bar shows feedback, atom count and unit-cell information. **Local Calculations** opens when a process starts. Closing this panel leaves the calculation running. Use the **View** menu to reopen a panel.

### Welcome page

Dimmed entries indicate an unavailable file or project manifest (`project.json`). The entry stays on the list and cannot open until the file returns. Switch back to VASPen or reopen the recent menu to refresh. For a moved file or project, use **Open** or **Open Project** to choose the new location. Missing registered structures are dimmed in the project tree and NEB structure picker.

The application hides inactive editing controls on the welcome page. Click a recent item to select it. Double-click or press Enter to open it. **Open** acts on the selected recent file. **Browse** opens a file picker. **New Structure** enters an empty editing workspace.

VASPen watches the loaded structure for changes made by other programs. If you have unsaved edits, decide whether to keep them before reloading the file.

## 6. 3D Viewport

| Gesture | Effect |
| --- | --- |
| Left drag | Rotate the view while in Select mode |
| Right or middle drag | Pan |
| Mouse wheel | Zoom. Atoms fade near the camera |
| Click an atom | Select the atom |
| Ctrl or Shift and click | Adjust the current selection |
| Shift and drag in Select mode | Box-select atoms |
| Esc | Cancel an active move or rotation |

The viewport uses orthographic projection. Use the **View** button to look along a world axis. **Reset View** fits the structure to the window. In-place edits generally preserve the view.

**View → Display Options** lets you preview background, lighting and atom-radius changes. The View menu also offers ball-and-stick, space-filling and wireframe styles. For a distance, angle or dihedral, select the tool and click two, three or four atoms in order. Measurements follow coordinate changes and disappear when a referenced atom is deleted.

## 7. Structure Editing

| Tool | How to use it |
| --- | --- |
| Select | Click or box-select. The Edit menu also offers invert, neighbor and connected selections |
| Add Atom | Pick an element from the shortlist or periodic table and click to place it |
| Move and Rotate | Drag selected atoms, check the result, then switch back to Select |
| Delete | Click an atom or bond. The Delete key removes selected atoms |
| Create Bond | Click two atoms. Choose single, double, triple or aromatic bond order in Edit |
| Freeze and Unfreeze | Set all three constraints for selected atoms. Use Properties to adjust individual directions |
| Detect Bonds | Recalculate bonds once. Automatic detection defaults to off and is skipped for structures with more than 1,000 atoms |

Double-click an editable table cell to change the element or coordinate. Frozen positions are read-only. After setting initial moments, inspect `ISPIN` and `MAGMOM` in the INCAR preview.

**Structure → Edit Lattice** previews changes to the cell. **Structure → Supercell** repeats the cell in each lattice direction. Operations that lose partial occupancy information ask for confirmation. Save modified models to a new file before creating a run.

## 8. Cleave a Surface

Use **Structure → Cleave Surface…** and set the Miller indices, number of interplanar spacings and total vacuum. The list of terminations fills in the background. Select a candidate to prioritize its preview. Check the surface compositions and actual thickness before clicking **Apply Surface**. The spacing count sets a minimum thickness. The number of atomic layers depends on the crystal and termination.

**Change the exposed face of an existing film**

1. Open Copper (111) slab under **Examples → Surfaces and sheets**. Choose **Structure → Cleave Surface…**. The dialog identifies the four-atom conventional fcc copper cell supplied as the parent crystal.
2. Enter `1 1 1`, four plane spacings and 15 Å vacuum. With a 1 × 1 in-plane repeat, expect four atoms, about 6.25 Å of film and a normal cell height of about 21.25 Å.
3. Try `0 0 1` or `2 1 1`. Each new face comes from the same parent bulk. The calculation excludes the original 24 Å gap and any edits specific to that film. Save a copy first to retain adsorbates, defects or other changes.

![Cleaving a new surface from the parent copper crystal](media/cut-en.png)

Indices refer to the selected crystal. Check its axes and choose a conventional cell for conventional Miller indices. See the [pymatgen surface model documentation](https://pymatgen.org/pymatgen.core.html#pymatgen.core.surface.SlabGenerator).

A surface generated in the current session normally keeps a parent crystal in memory. A standalone POSCAR does not contain this reference. For an external sheet with two periodic axes or a prominent gap, click **Choose bulk crystal…** to supply the original bulk. Confirm the current cell as a bulk crystal only for a genuine three-dimensional material, such as a porous framework. A finite film cannot uniquely determine missing layers. To retain the film and adjust its spacing, use **Adjust existing vacuum…**.

## 9. Re-box Slab

Open the copper (111) example and choose **Structure → Re-box Slab…**. It starts with 36 atoms and a 24 Å gap. At 15 Å total vacuum, it retains 36 atoms and a film thickness of about 6.25 Å. A margin of 7.5 Å per side gives a perpendicular height of about 21.25 Å.

![Normal gap, thickness and live preview for the copper film](media/rebox-en.png)

- **Surface plane** sets the direction of measurement. Choosing ab adjusts the component of c perpendicular to ab. In a tilted cell this can differ from the length of c. Check the suggested plane, which uses periodicity and the widest gap.
- **Join layers split at the cell boundary** places the seam in the largest empty interval and rejoins the layers by full original lattice translations. Inspect films with several similar gaps carefully. Nonperiodic directions keep their existing separation by default.
- **Make the adjusted vector perpendicular** removes its in-plane component. By default the existing shear is retained. Two independent periodic vectors are enough to construct a missing third vector.

Total vacuum ranges from 0.5 to 100 Å and defaults to 15 Å. The in-plane vectors, atom order, mixed occupancies, constraints and initial magnetic moments are preserved. Choose **Apply Vacuum** to update the model. You can undo in one step or save to a new file.

## 10. Symmetry

Use **Structure → Find Symmetry** to see the space group of a periodic structure or the point group of a molecule. For a periodic model you can also symmetrize positions or convert to a conventional or primitive cell. The number and order of atoms or the cell orientation may change. Keep the source and save a separate copy after inspection.

## 11. Wrap atoms and box molecules

**For an existing periodic cell**, choose **Structure → Wrap Atoms into Cell**. VASPen moves atoms into the primary cell by whole lattice translations along periodic directions. The cell and nonperiodic directions remain unchanged. Individual atoms are wrapped separately, so a molecule crossing a boundary may look split. For a film that needs to be joined at a boundary, see section 9.

**For a molecule**, choose **Structure → Molecule in a Box…**. Saving to POSCAR or CIF and starting a new calculation also offer this dialog. An orthorhombic box uses the molecular span plus two margins along each axis. A cubic box uses the largest resulting length for all sides. Custom lengths can match boxes for different structures. Each length must exceed the corresponding molecular span.

![Benzene in an orthorhombic box, with distances between copies](media/box-en.png)

This dialog uses **vacuum per side**, from 0.5 to 50 Å with a default of 5 Å. In an orthorhombic box, 5 Å on each side gives a 10 Å gap between adjacent bounding boxes. Check the preview and click **Create Box**. Bond lengths and angles stay unchanged. Undo reverses the edit in one step.

## 12. NEB Workflow

1. Open the initial structure. Click **New Calculation…** and choose **NEB**.
2. In POSCAR, select both endpoints from disk or from the current project. Check the cell, elements and atom counts. Atom i must correspond to atom i in the other file. An ordering warning does not trigger automatic remapping.
3. Choose 1–98 intermediate images. The initial suggestion divides the path length by 0.8 Å and rounds up, with a minimum of one.
4. Choose linear interpolation or IDPP, then click **Interpolate**. Linear interpolation follows minimum-image displacements. If atoms approach too closely, try IDPP and inspect the images again. Check the path manually for either method.
5. Click an intermediate image to preview it, move or rotate atoms, edit bonds or undo changes to that image. Endpoints are locked. Interpolating again asks before discarding manual frame edits.
6. Fully frozen atoms stay at their initial positions. Conflicting positions at the final endpoint block interpolation. Partially fixed atoms are interpolated and retain their directional flags on export.
7. Check `IMAGES` in INCAR. For three intermediate images, the structure files are `00/POSCAR` through `04/POSCAR`, with 00 and 04 as endpoints. INCAR, KPOINTS and the optional POTCAR go in the top-level folder.

Try `examples/06-neb/ethane_rotation/`. The NEB preset contains VTST-style tags. Verify that your VASP executable supports the selected settings.

## 13. Generating VASP Inputs

Use **New Calculation…** to open all four input tabs. Select the calculation type before editing. Changing the type loads a preset and may replace manual settings. Switching tabs or changing the destination keeps your edits.

![Single-file save, project and folder destinations, and the editable run name](media/calculation-en.png)

| Action | What is saved |
| --- | --- |
| **Save…** at the top right of the tabs | Only the active file, under the name you choose. The editor stays open. Export NEB structures as a set |
| **Files only → Export Files** | The input set goes directly to the displayed folder. Confirm any replacements. No run is added to the project |
| **Project run → Create Run** | A numbered folder and `run.json` under the project's `runs/` folder. The new run appears in Project |
| **Project run → Create and Run Locally…** | The run is saved first. A separate review opens before launch. Cancelling the review leaves the prepared run in place |

With a periodic structure open, the INCAR, KPOINTS and POTCAR shortcuts under **Calculate** select the corresponding tab. You can still use the separate INCAR editor before loading a structure.

**How names work.** The suggested name combines the calculation type with the source filename. For `POSCAR` or `CONTCAR`, VASPen uses the formula to distinguish structures. The suggestion follows changes of calculation type until you edit it. Use the curved arrow or clear the name and leave the field to resume automatic naming.

The directory name includes a numeric prefix. Letters are lowercased and separators such as spaces and underscores become hyphens. Chinese names are supported. Check the directory preview above the name. **Files only** suggests a subfolder. An explicitly chosen output folder stays in place.

### 13.1 INCAR presets

These are selected starting values in the application. Choose actual parameters based on the system, pseudopotentials and convergence tests.

| Tag | SCF | Optimization | Band | DOS | Optical |
| --- | --- | --- | --- | --- | --- |
| ENCUT | 400 | 400 | 400 | 400 | 400 |
| ISMEAR | 0 | 0 | 0 | −5 | 0 |
| SIGMA | 0.05 | 0.05 | 0.05 | 0.05 | 0.01 |
| EDIFF | 1E-6 | 1E-6 | 1E-6 | 1E-6 | 1E-6 |
| EDIFFG | — | −0.01 | — | — | — |
| IBRION | — | 2 | — | — | — |
| ISIF | — | 3 | — | — | — |
| NSW | — | 100 | — | — | — |
| ISPIN | 1 | 1 | 1 | 1 | 1 |
| LORBIT | — | — | — | 11 | — |
| NEDOS | — | — | — | 2001 | 2000 |
| LOPTICS | — | — | — | — | T |
| CSHIFT | — | — | — | — | 0.1 |

- Double-click a table value to edit it. The preview updates automatically. You can also edit the preview directly. Click **Sync Table from Preview** before returning to table edits. Correct duplicate tags, missing values and invalid lines before saving.
- Suggested lines starting with `#` are comments. The ENCUT estimate uses ENMAX from the potential datasets. Verify the cutoff for your own calculation.
- The band preset uses `ICHARG = 11` and requires a compatible CHGCAR. To produce it in a preceding SCF run, change the SCF default `LCHARG = F` to T. Place the required file in the band directory. The launch check does not prepare such dependencies.
- The NEB preset includes `EDIFFG = -0.02`, `IBRION = 3`, `POTIM = 0`, `IOPT = 1`, `ICHAIN = 0`, `NSW = 500`, `SPRING = -5` and `LCLIMB = .TRUE.`. Interpolation fills `IMAGES`.

### 13.2 KPOINTS modes

| Mode | Use |
| --- | --- |
| Automatic | Set the spacing in units of 2π/Å and inspect the estimated mesh. The output contains an explicit regular mesh |
| Manual mesh | Set the three mesh sizes and choose Gamma-centered or Monkhorst-Pack sampling |
| Line mode | Edit a path through high-symmetry points and the number of points per segment, initially 20 |

The band preset selects line mode and tries to suggest a path for the cell. Verify the labels and actual cell before running. A molecule needs a periodic cell before you can derive a mesh from its lattice.

### 13.3 POTCAR

In **Edit → Preferences → Pseudopotential Library**, select the folder containing version directories. An example layout follows.

```text
potentials/
  potpaw_PBE.64/
    C/
      POTCAR
    Si/
      POTCAR
```

Select PBE, PBE_new, LDA or PW91 and check each variant, such as `Fe_pv`. The application concatenates the datasets in POSCAR element order. Some `*_h` transition-metal datasets contain pseudo-hydrogen. This label does not represent an extra hydrogen atom in the model.

If no library is set, exporting the input set skips POTCAR. If a selected dataset is absent, correct the folder or variant. Keep private libraries, POTCAR files and calculation projects out of public repositories.

### 13.4 POSCAR

Direct (fractional) coordinates are the default. Cartesian coordinates are also available. When constraints are present, inspect the `Selective dynamics` line and each atom's flags. `F` means fixed, `T` means movable. POSCAR cannot preserve partial site occupancies. Check the exported elements when the application warns about disorder.

## 14. Settings

Use **Edit → Preferences** for language, light or dark theme, default calculation type, POSCAR coordinates, pseudopotential library and local execution settings. **View → Language** also changes the language. Theme and language changes apply immediately. Restart after changing the live bridge setting to re-establish the connection.

On Windows, VASPen uses settings stored for the current system user. The installation folder preference, recent files and projects, and window layout are stored outside the application folder.

## 15. Supported Formats

Structure formats include CIF, XYZ, EXTXYZ, POSCAR, CONTCAR, XSF, PDB, ASE JSON, CUBE, TRAJ and DB. Extensionless POSCAR and CONTCAR names are recognized. Use the project commands or text viewer for `project.json` and `run.json`.

## 16. Examples and Materials Project

### 16.1 Browse the offline library

Click **Examples** on the welcome page or choose **File → Example Library…**. The 20 exercises cover basic operations, bulk crystals, surfaces and sheets, molecules, disorder and large cells, and NEB paths. Filter by name, formula or filename. The complete [exercise index](../examples/README.md) is available offline.

![Diamond in the example library, with its lattice parameters and exercise](media/examples-en.png)

- Select a row and read the exercise below the model. Drag to rotate, scroll to zoom or right-drag to pan. **View 2 × 2 × 2** repeats a small cell for inspection. Opening it keeps the original cell.
- Click **Open Example** to load the selection into the workspace. Start with diamond and measure a nearest C–C distance. Expect about 1.54 Å. After editing a bundled example, Ctrl+S asks you to save a copy outside the library.
- For NEB, switch between **Initial** and **Final** to inspect the pair. **Prepare NEB…** loads both endpoints in order. **Open Example** loads only the selected frame.

### 16.2 Find a material in Materials Project

Choose **Materials Project** on the welcome page or in the File menu. The default [MP OPTIMADE service](https://www.optimade.org/providers-dashboard/providers/mp.html) allows public structure queries without a key. A request starts when you search, press Enter or click a suggested material.

1. Enter `mp-149` to inspect silicon. Use `TiO2` or `LiFePO4` to compare structures. Element symbols are case-sensitive.
2. Each page holds up to 25 records. Select a row to inspect the composition, crystal, site count, lattice parameters and available thermodynamic data. Switching rows on the same page uses data already in memory. **View on MP** opens the source record in your browser.
3. For a project run, choose **Save CIF and Open…** and pick a directory. A file such as `mp-149.cif` contains the selected structure and a comment with its source. Click **New Calculation → Project run**. For this example, the suggested static run name is `scf-mp-149`.
4. To edit first, choose **Import Structure**. This loads an unsaved model in memory. Save it before creating a project run. VASPen asks before replacing an edited model.

![Materials Project preview of silicon with a lattice summary and energies by method](media/mp-en.png)

The illustration uses [Materials Project entry mp-149](https://next-gen.materialsproject.org/materials/mp-149). Data can change. Record the ID, access date and calculation method for research and follow the [MP citation guidance](https://docs.materialsproject.org/frequently-asked-questions).

### 16.3 Read the preview

| Field | Interpretation |
| --- | --- |
| Sites and element counts | Counts refer to the original cell. The silicon example imports two sites even with display repetition enabled |
| Local group | If MP omits symmetry, VASPen estimates it with spglib at a tolerance of 0.01 Å. Results can depend on tolerance |
| Cell density | Uses the full cell volume, including vacuum in a slab |
| Formation energy and energy above hull | Values in eV/atom depend on the method and reference phases. Compare within the same reference scheme |
| E hull | Public results use the GGA/GGA+U/r²SCAN mixed scheme only. Sorting affects the current page. Missing values appear as “—” and sort last |

Different phases can share a formula. Check the space group, cell and atomic positions before choosing one. MP import accepts ordered periodic structures. The dialog flags unsupported records. MP Summary can also supply band gaps, magnetic order and stability flags where available.

### 16.4 Credentials, privacy and connection issues

- A search sends the formula or ID and necessary filters and pagination parameters to MP. The application keeps local structures, file paths, calculation results and pseudopotentials on your machine. It caches up to three pages in memory until you close the window.
- **Use API key…** checks `MP_API_KEY` and otherwise prompts for a personal key. The key goes in the official API request header. VASPen does not save it in preferences, projects or logs. **Use public access** or closing the dialog ends key use. Any environment variable you set remains under your control. See the [MP API guide](https://docs.materialsproject.org/downloading-data/using-the-api/getting-started).
- Click **Retry search** after a dropped connection or timeout. If a page fails to load, the previous page stays available. Wait before retrying a rate-limited request. For certificate errors check the system clock, network and certificate trust settings. The structure service and the web application can have different availability.
- Saved structures, projects and runs can contain research data. Review files before sharing. Keep personal keys and pseudopotentials private.

## 17. FAQ

**Where is Create Run? I only see Export Files.**

Select **Project run**. If there is no active project, choose **New Project…** or **Open Project…** next to the name. The editor retains your parameters.

**Where is the local launch button?**

Select **Project run**. The file-only destination does not launch VASP. To run an existing calculation, select it in the project tree and click **Run Locally…**.

**Where did the files go?**

Project runs live in `runs/<number-and-name>/`. File-only exports go to the **Output folder**. A single-file save uses the path you chose in the save dialog.

**Why is Start calculation unavailable?**

Read the launch and input checks. Select the installation folder containing `bin`. Restore missing or empty inputs, then click **Check again**. For NEB, verify the number of images. If the current structure has unsaved edits, use **Save Structure As…** first.

**Why is there no output or elapsed time?**

Open **View → Local Calculations** and select the run. VASP may buffer output after launch. If the process exited, check its exit code and `vasp.out`. A separate MCP server has its own list of jobs.

**Why can’t I move atoms?**

Check constraints, the active tool and any open surface or NEB preview. Close the preview and try again.

**Startup is slow, an old icon appears or the 3D view is blank.**

The splash screen closes when the main window is ready. If a shortcut still shows an old icon, check **Help → About VASPen**. Let any calculations finish, save your work and close the old version before launching `VASPen.exe` from the newly extracted folder. Check that any pinned shortcut points to the new executable. For a persistently blank 3D view, check driver support for OpenGL 3.3.

**What should I include in a bug report?**

Include the version, operating system, language, display scaling and steps to reproduce the issue. Windows release logs are at `%LOCALAPPDATA%\VASPen\vaspen.log`. Share only the relevant excerpts after removing usernames, paths, tokens, project names and confidential data. Keep complete calculation folders private.

## 18. Calculation Projects

A project is an ordinary folder. VASPen saves its manifest automatically. Each run has its own directory. The first diamond SCF run could look like this.

```text
Diamond/
  project.json
  structures/
    C_diamond.vasp
  runs/
    001-scf-c-diamond/
      run.json
      POSCAR
      INCAR
      KPOINTS
      POTCAR
      vasp.out
```

The `run.json` card records the source, generation settings and edit history. The example assumes POTCAR is present and the run has launched at least once. Double-click the run to open its editor. Click **Apply** to write edits. Double-click a file to inspect the structure or text. While a run is active, its editor is read-only. Check actual files in the run directory when reviewing the calculation.

**Delete Run** removes the entire folder. Back up anything you want to keep. Runs marked `submitted` or `running` are protected. **Close Project** only detaches the project from the window.

### 18.1 Run VASP locally

1. Select a run or one of its files and click **Run Locally…**. For a new run, choose **Create and Run Locally…** in the calculation window.
2. Check the working directory. Select the VASP installation folder containing `bin/vasp_std`, `bin/vasp_gam` or `bin/vasp_ncl`. On Windows, the executables have an `.exe` suffix.
3. Set the executable and MPI rank count for this launch. VASPen looks for `mpiexec` in the same `bin` directory. Without it, the review shows serial execution and launches a single process. A successful launch saves the installation folder. Change the default executable and rank count in Preferences.
4. Check the required inputs. VASPen checks that files exist and contain data. A hand-written INCAR with explicit `KSPACING` can omit KPOINTS. For NEB, the application also checks frame directories. Review the parameters, potential datasets and any additional dependencies yourself.
5. Click **Start calculation**. **Run again** replaces `vasp.out` and may overwrite other results. Create another run if you want to keep the existing results.

![Launch review showing the run directory, VASP executable, MPI ranks and input checks](media/launch-en.png)

### 18.2 Monitor local calculations

The **Local Calculations** panel opens automatically. Each row shows the most recent launch of one run during this session. Select a row for elapsed time, process ID, launch mode and recent output.

![Example run showing status, elapsed time, output and stop controls](media/monitor-en.png)

The project name, process ID and log above are illustrative. Your own output depends on the installed VASP application.

- **View Output** opens a read-only viewer. Double-click `vasp.out`, `OSZICAR` or `OUTCAR` to follow updates. Scroll up or select text to pause. Check **Follow latest output** to resume. Large files display the last 512 KiB.
- **Stop Job** asks for confirmation and leaves existing files on disk. **Stop All** affects all projects managed by the current launcher. Closing the panel leaves processes running.
- Exit code zero records `done`. Other codes record `failed`. A requested stop followed by a nonzero exit displays **Stopped**. **Check convergence separately.** The application makes no estimate of percent complete.
- A job that finishes after you switch projects updates the original project. Keep the launching application or MCP server open for status updates. If you exit with **Keep Running**, the process may continue and its label may stay at `running`. Confirm that the process has ended before using **Set Status** to reset the label. Avoid launching two processes in the same folder.
- Manually setting `done` requires CONTCAR or OSZICAR. Only the launcher sets `running`. If two projects share a run ID, wait for the active job with that ID to finish before launching the other one.

## 19. MCP Server

MCP clients can use VASPen’s structure, file, project and local execution tools. Skip this section if you only use the graphical interface.

### 19.1 Installation

Install from source with `pip install -e ".[mcp]"`. Windows releases with the optional MCP component include `VASPen/vaspen-mcp/vaspen-mcp.exe`. Use `--version` to display the version or `--selftest` to verify imports and tool registration.

### 19.2 Client configuration

Add a server using standard input and output. The following example assumes that the command is on PATH. For the Windows package, replace `command` with the location of the executable in your private client configuration.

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

### 19.3 Tools and workflows

| Goal | Selected tools |
| --- | --- |
| Read and write structures | `open_structure`, `get_structure_info`, `list_atoms`, `save_structure` |
| Edit and analyze | `make_supercell`, `set_fixed_atoms`, `set_magmoms`, `measure`, `analyze_symmetry` |
| Prepare surfaces and paths | `list_slab_terminations`, `cut_surface`, `rebox_slab`, `neb_check`, `neb_setup` |
| Manage files and projects | `generate_inputs`, `open_project`, `create_run`, `get_run`, `update_run`, `read_run_file` |
| Run locally | `submit_run`, `list_jobs`, `stop_job` |
| Render a structure | `render_preview` |

### 19.4 Notes

Tools use zero-based atom indices, Å for distances and degrees for angles. With the live bridge enabled and connected, operations affect the window's structure and project. A standalone process has its own session and job list.

The `run_python` option in Preferences allows a client to run code with the application's permissions. Use trusted clients only. Disable code execution if you do not need it. Check targets and existing results before overwriting files, deleting runs or relaunching calculations.

## 20. License and Credits

Developed by Hare80. VASPen is distributed under the MIT License. See `LICENSE` for the full terms. The interface uses PySide6 and Qt OpenGL. Structure processing relies on ASE, pymatgen, spglib, NumPy and SciPy. Obtain VASP and pseudopotentials separately.
