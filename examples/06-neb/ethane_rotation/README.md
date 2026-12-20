# NEB · Ethane Methyl Rotation

In a 10 Å cubic box, one methyl group of ethane (C₂H₆) rotates by 120°
around the C–C axis (staggered → staggered, passing through the
eclipsed geometry).

- `initial/POSCAR` — staggered conformation
- `final/POSCAR` — one CH3 group rotated by 120°

## Try it in VASPen

Choose **File → Example Library → NEB paths**. Select **Ethane methyl rotation** and click **Prepare NEB…**. Both endpoints load into the POSCAR tab, even if you previewed the final frame last.

To load them manually, open `initial/POSCAR`, choose **Calculate → New Calculation… → NEB**, and browse to `final/POSCAR` in the POSCAR tab.

Select five intermediate images and interpolate with **Linear**. Inspect image 03. In this pair the shortest C–H distance contracts to about 0.65 Å and the closest H–H distance to about 0.88 Å. A rotating group follows an arc, so interpolating each Cartesian position on a straight line squeezes the group.

Repeat with **IDPP**. For the same five images the corresponding distances in image 03 are about 1.09 Å and 1.68 Å. Check the other frames as well. Both paths use the same endpoints and image count.

Before exporting, check `IMAGES` in INCAR and the endpoint order. Save outside this example folder. The interpolated geometry is a starting guess for NEB. It does not establish a barrier or a converged transition state.
