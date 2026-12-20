# VASPen example library

[中文](README.zh-CN.md) · [English user guide](../docs/user-guide-en.md)

Click **Examples** on the welcome page or choose **File → Example Library…**. The 20 exercises in six groups use 17 single structures and three NEB pairs, or 23 structure files. You can preview and explore all of them offline without a VASP installation.

**First exercise.** Select Diamond under Getting started and click **Open Example**. Measure a nearest C–C distance in the workspace. Expect about 1.54 Å. Choose **New Calculation** to inspect the four SCF input tabs. Save copies and projects outside the examples directory.

## 1. Getting started

| Structure | Formula | Sites | Exercise |
| --- | --- | ---: | --- |
| [Diamond](01-basics/C_diamond.vasp) | C | 8 | Rotate the cell, measure a nearest C–C distance and prepare an SCF run. |
| [Silicon · diamond cubic](01-basics/Si_diamond.vasp) | Si | 8 | Compare its lattice with diamond and convert this conventional cell to a primitive cell. |
| [Sodium chloride · rock salt](01-basics/NaCl_rocksalt.vasp) | NaCl | 8 | Inspect the coordination and match the species order in POSCAR and POTCAR. |

## 2. Bulk crystals

| Structure | Formula | Sites | Exercise |
| --- | --- | ---: | --- |
| [Copper · fcc primitive cell](02-bulk/Cu_bulk_primitive.vasp) | Cu | 1 | The primitive cell has one Cu atom. Repeat the view, then use Symmetry for the conventional cell. |
| [Iron · bcc supercell](02-bulk/Fe_bcc_2x2x2.vasp) | Fe | 16 | Set initial magnetic moments and check ISPIN and MAGMOM in the INCAR preview. |
| [Magnesium · hcp](02-bulk/Mg_hcp.vasp) | Mg | 2 | Inspect a non-orthogonal cell and switch between fractional and Cartesian coordinates. |
| [Gallium arsenide · zinc blende](02-bulk/GaAs_zincblende.vasp) | GaAs | 8 | Choose the Band Structure preset and inspect the suggested high-symmetry path. |
| [Zinc oxide · wurtzite](02-bulk/ZnO_wurtzite.vasp) | ZnO | 4 | Adjust the KPOINTS spacing and compare mesh counts along all three lattice vectors. |
| [Titanium dioxide · rutile](02-bulk/TiO2_rutile.vasp) | TiO2 | 6 | Check tetragonal symmetry and compare structures with the same composition. |
| [Barium titanate · perovskite](02-bulk/BaTiO3_perovskite.vasp) | BaTiO3 | 5 | Inspect Ti–O coordination and compare terminations of a (001) cut. |

## 3. Surfaces and sheets

| Structure | Formula | Sites | Exercise |
| --- | --- | ---: | --- |
| [Copper (111) slab](03-surfaces/Cu_111_slab.vasp) | Cu | 36 | Re-box to 15 Å total vacuum. Check that all 36 sites remain. For a new face, cleave from the conventional cell of the [paired copper crystal](02-bulk/Cu_bulk_primitive.vasp). |
| [Graphene · 3 × 3](03-surfaces/graphene_3x3.xyz) | C | 18 | Inspect the lattice and two periodic directions saved in extended XYZ. |
| [Molybdenum disulfide monolayer](03-surfaces/MoS2_monolayer.vasp) | MoS2 | 3 | Use a side view to see the S–Mo–S sandwich and the vacuum along c. |

## 4. Molecules

| Structure | Formula | Sites | Exercise |
| --- | --- | ---: | --- |
| [Carbon dioxide](04-molecules/CO2.xyz) | CO2 | 3 | Measure the O–C–O angle, then wrap the molecule in a periodic cell. |
| [Benzene](04-molecules/benzene.xyz) | C6H6 | 12 | Inspect the ring, edit bond orders and set the vacuum before writing a POSCAR. |

## 5. Disorder and large cells

| Structure | Formula | Sites | Exercise |
| --- | --- | ---: | --- |
| [Lead zirconate titanate · partial occupancy](05-advanced/PZT_disordered.cif) | Pb(Zr,Ti)O3 | 5 | Inspect the mixed site. Keep the original CIF because POSCAR cannot preserve partial occupancies. |
| [All-silica MFI zeolite](05-advanced/MFI_zeolite.vasp) | SiO2 | 288 | Switch between space filling and wireframe to inspect channels in a large cell. |

## 6. NEB paths

Switch between **Initial** and **Final**, then click **Prepare NEB…** to load both in the correct order. Site counts are per endpoint. Interpolation creates a starting path. A barrier or transition state requires a separate calculation.

| Structure | Formula | Sites | Exercise |
| --- | --- | ---: | --- |
| [Ethane methyl rotation](06-neb/ethane_rotation/README.md) · [initial](06-neb/ethane_rotation/initial/POSCAR) · [final](06-neb/ethane_rotation/final/POSCAR) | C2H6 | 8 | Use five intermediate images and compare C–H and H–H distances in image 03 for linear and IDPP paths. |
| [Au(111) vacancy hop](06-neb/au111_vacancy_hop/README.md) · [initial](06-neb/au111_vacancy_hop/initial/POSCAR) · [final](06-neb/au111_vacancy_hop/final/POSCAR) | Au | 35 | Check atom order, frozen layers and selective-dynamics flags across the images. |
| [Adsorbate migration on carbon](06-neb/adsorbate_migration/README.md) · [initial](06-neb/adsorbate_migration/initial/POSCAR) · [final](06-neb/adsorbate_migration/final/POSCAR) | C16HOP | 19 | Compare adsorption sites and inspect the interpolated path for collisions with the substrate. |

## About these files

The silicon, monolayer MoS₂ and CO₂ examples use idealized teaching geometries constructed for this collection. The remaining files come from the existing public VASPen examples. The PZT CIF retains the original header. Site counts refer to the original files, even when the preview repeats a cell. Check the lattice, occupancies, vacuum and parameter convergence before using a structure for research.

The [catalog](catalog.json) lists only bundled exercises. Materials Project has a separate entry point. Saving a material does not add it to the library.
