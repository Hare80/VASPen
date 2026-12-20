# NEB · Adsorbate Migration on Carbon

A P–O–H functional group migrating between two surface sites on a
carbon framework (C16 P O H, 19 atoms; ~7.3 × 6.5 Å in-plane cell,
γ ≈ 117°, with vacuum along c). The oxygen atom moves 1.31 Å between
the endpoints.

- `initial/POSCAR` — the group bound at one site
- `final/POSCAR` — the group at the neighboring site

Structure data taken from a published NEB demonstration dataset.

## Try it in VASPen

Choose **File → Example Library → NEB paths**. Select **Adsorbate migration on carbon** and click **Prepare NEB…**. Both endpoints load into the POSCAR tab, even if you previewed the final frame last.

To load them manually, open `initial/POSCAR`, choose **Calculate → New Calculation… → NEB**, and browse to `final/POSCAR` in the POSCAR tab.

Choose **Interpolate** with two or three intermediate images. Rotate the view to check the lateral path and clearance above the carbon layer. Compare the linear and IDPP guesses and inspect any short contact before submitting a calculation.

Before exporting, check `IMAGES` in INCAR and the endpoint order. Save outside this example folder. The interpolated geometry is a starting guess for NEB. It does not establish a barrier or a converged transition state.
