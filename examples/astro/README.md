# JWST clump detection with SFW

These scripts port the `ops-astro` JWST notebooks, which used the torch
`offgrid` library, to the C++ solver in this package. The reusable code is in
`sfw.astro`; the scripts load data, run it and make figures.

## Setup

```bash
uv pip install -e '.[astro]'          # adds stpsf, astropy and matplotlib
export STPSF_PATH=$PWD/../stpsf-data  # reference data stpsf needs for JWST PSFs
```

FITS loading works with the base install, since `photutils` brings in
`astropy`. Only the scripts that generate a JWST PSF need the `astro` extra and
`STPSF_PATH`.

The scripts read images from `../ops-astro/data/` by default; pass `--image`
to use another file.

## Scripts

| script | notebook | what it does |
|---|---|---|
| `clump_reconstruction.py` | `OPS_tuto_clumps.ipynb` | Solves an F444W crop with a Gaussian PSF and plots the detections, the residual, the dual certificate and a super-resolved rendering. |
| `compare_psf.py` | | Solves the same crop twice, with a Gaussian guessed from the FWHM and with one fitted to the JWST PSF, and prints and plots the difference. |
| `field_dependent.py` | `OPS-with-Patchify.ipynb` | Samples the PSF width across the detector with `stpsf`, interpolates it with `scipy`, and solves the image tile by tile with the local width. |
| `compare_fov.py` | | Runs the tiled solve with one width everywhere and with the local widths, and reports run time, clump count and residual RMS against a full-frame solve. |
| `bench_custom_psf.py` | | Compares a fitted Gaussian with the JWST PSF stamp itself (`sfw.KernelPSF`): position RMSE on synthetic sources with known positions, then residual, clump count and run time on a real crop. |
| `compare_psf_modes.py` | | Solves one image with a Gaussian, with one JWST stamp, and with a stamp that varies across the field (`run_field_dependent(psf_fn=...)`), and plots detections and residuals. |

```bash
uv run python examples/astro/clump_reconstruction.py
uv run python examples/astro/compare_psf.py
uv run python examples/astro/field_dependent.py
```

Figures are written to `reconstructions/`.

## PSF choices

There are three ways to model the JWST PSF, from cheapest to closest to the
instrument:

1. A Gaussian whose width is fitted to the JWST PSF with
   `sfw.psf.fit_gaussian_sigma`.
2. The JWST PSF stamp itself, passed as `sfw.KernelPSF(stamp)`. One stamp is
   used for the whole image.
3. A stamp or a width that changes across the field, through
   `astro.run_field_dependent`. It solves the image in overlapping tiles, each
   with the PSF at its centre. `build_sigma_map` interpolates widths sampled at
   a few detector positions.

Tiles add seams and cost time, so use the third option only when the PSF
changes noticeably over the image. `compare_fov.py` and `compare_psf_modes.py`
show the difference on real data.
