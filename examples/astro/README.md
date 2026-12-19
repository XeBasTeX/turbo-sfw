# JWST clump detection with SFW

These scripts port the `ops-astro` JWST notebooks, which used the torch
`offgrid` library, to the C++ solver in this package. The reusable code is in
`sfw.astro`; the scripts load data, run it and make figures.

## Setup

```bash
uv sync --extra astro  # adds stpsf, astropy and matplotlib
```

The scripts that generate a JWST PSF also need stpsf's reference data, in the
version that matches the installed stpsf (see the [stpsf installation
guide](https://stpsf.readthedocs.io/en/stable/installation.html)). stpsf looks
in `~/data/stpsf-data` by default; set `STPSF_PATH` only if the data is
elsewhere. An out-of-date copy makes stpsf print a "reference files" banner
and the script stops.

FITS loading works with the base install, since `photutils` brings in
`astropy`.

The scripts read images from the separate `ops-astro` checkout: the directory
in `SFW_ASTRO_DATA` if set, otherwise `../ops-astro/data/` next to this repo.
Pass `--image` to use another file.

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
uv run python examples/astro/clump_reconstruction.py  # ~1 s
uv run python examples/astro/compare_psf.py           # ~6 s
uv run python examples/astro/bench_custom_psf.py      # ~10 s
uv run python examples/astro/compare_psf_modes.py     # ~20 s
uv run python examples/astro/compare_fov.py           # ~30 s
uv run python examples/astro/field_dependent.py       # ~70 s
```

Run them from the repository root. Times are for an Apple M2 Max, most of it
spent generating JWST PSFs. Figures are written to `reconstructions/`.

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
