# JWST clump detection with SFW

Ports the `ops-astro` JWST notebooks (originally on the torch `offgrid` library)
onto the packaged C++ SFW backend (`sfw.create_runner(backend="cpp")`). The
reusable pieces live in `sfw.astro`; these scripts are runnable drivers.

## Setup

```bash
uv pip install -e '.[astro]'        # pulls stpsf, astropy, matplotlib
export STPSF_PATH=$PWD/../stpsf-data # stpsf reference data (for the JWST PSF)
```

`astropy` (FITS I/O) comes with the base install via `photutils`; only the real
JWST-PSF generation (`stpsf`) needs the `astro` extra + `STPSF_PATH`.

Data defaults point at `../ops-astro/data/` (override with `--image`).

## Scripts

| script | notebook | what it does |
|---|---|---|
| `clump_reconstruction.py` | `OPS_tuto_clumps.ipynb` | load F444W crop → SFW (Gaussian σ) → overlay, residual, dual certificate, super-res render |
| `compare_psf.py` | — | same crop with a **naive** Gaussian (FWHM guess) vs a **JWST-PSF-fit** σ; prints a metrics table + comparison figure |
| `field_dependent.py` | `OPS-with-Patchify.ipynb` | sample σ across the detector FoV (`stpsf` + `scipy` interpolation) and run SFW patch-by-patch with the local σ |
| `compare_fov.py` | — | non-FoV (constant σ) vs FoV (per-patch σ) through the **same** patching path; reports speed / clumps / residual RMS, plus a full-frame reference |
| `bench_custom_psf.py` | — | fitted-Gaussian σ vs the **true JWST PSF kernel** in C++ (`create_runner(psf=…)`); synthetic ground-truth localization RMSE + real-crop residual/clumps/runtime |
| `compare_psf_modes.py` | — | 3-way image: Gaussian σ vs single true PSF vs **FoV-dependent true PSF** (`run_field_dependent(psf_fn=…)`); overlays + residuals |

```bash
uv run python examples/astro/clump_reconstruction.py
uv run python examples/astro/compare_psf.py
uv run python examples/astro/field_dependent.py
```

Figures are written to `reconstructions/`.

## PSF handling

The SFW forward operator is **isotropic-Gaussian only** in every backend. The
real (field-dependent) JWST PSF is bridged in by fitting an **effective Gaussian
σ** (`sfw.astro.fit_gaussian_sigma`) — a single σ, or a `scipy`-interpolated
σ-map across the field (`build_sigma_map` + `run_field_dependent`). A true
non-Gaussian / per-atom field-dependent convolution in the C++ kernel is a
larger effort, sketched in `../../JWST.md` (eigen-PSF + FFT).
