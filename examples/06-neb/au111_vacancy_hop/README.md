# NEB · Au(111) Surface Vacancy Hop

A 3×3 four-layer Au(111) slab with one surface vacancy (35 atoms). In
the final structure a neighboring surface atom hops into the vacancy
site (path length 2.84 Å).

- `initial/POSCAR` — vacancy at a hollow site
- `final/POSCAR` — a neighbor hopped into the vacancy

The bottom two layers carry `F F F` selective-dynamics flags (18 atoms
fully frozen) and the rest of the slab is free (`T T T`, 17 atoms) —
only one of the free atoms actually hops (2.84 Å) into the vacancy.
Interpolation keeps the frozen atoms exactly in place.

## Try it in VASPen

Choose **File → Example Library → NEB paths**. Select **Au(111) vacancy hop** and click **Prepare NEB…**. Both endpoints load into the POSCAR tab, even if you previewed the final frame last.

To load them manually, open `initial/POSCAR`, choose **Calculate → New Calculation… → NEB**, and browse to `final/POSCAR` in the POSCAR tab.

Use five intermediate images and choose **Interpolate**. Rotate to a side view and compare images 00, 03 and 06. Check that all 18 bottom-layer atoms stay in place with `F F F` flags. Track the mobile atom through the vacant surface site.

Before exporting, check `IMAGES` in INCAR and the endpoint order. Save outside this example folder. The interpolated geometry is a starting guess for NEB. It does not establish a barrier or a converged transition state.
