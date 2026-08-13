# OG-SMLM — Sliding Frank-Wolfe for SMLM

Off-the-grid sparse reconstruction for Single Molecule Localization Microscopy
(SMLM). The [Sliding Frank-Wolfe (SFW)](https://hal.science/hal-02361722)
algorithm recovers discrete Radon measures — positions and amplitudes of
fluorescent molecules — from blurry image stacks, without committing to a
pixel grid.

Three faces:

- **Python library** — `import sfw` for scripting and notebooks
- **CLI** — `sfw-reconstruct stack.tif --output out.npz` for headless / HPC runs
- **napari plugin** — interactive reconstruction in the napari viewer

The solver is a C++ pybind11 backend: cppoptlib L-BFGS (`cpp`, default) with an
optional Ceres backend (`ceres`).

## Install

```bash
pip install og-smlm                  # C++ backends (cpp + ceres)
pip install og-smlm[napari]          # + napari plugin
pip install og-smlm[astro]           # + JWST / astronomy helpers (sfw.astro)
pip install og-smlm[all]             # everything
```

Pre-built wheels are published for Linux (x86_64) and macOS (arm64) on Python
3.12 and 3.13. The Linux wheels ship with the cppoptlib backend only —
Ceres-Solver is not in the manylinux base image, so `backend="ceres"` requires
a from-source build there (`apt install libceres-dev` then
`pip install --no-binary og-smlm og-smlm`). macOS wheels include both
backends. On other platforms `pip` will build from source — you'll need
a C++20 compiler and Eigen (Ceres optional). See [Building from source](#building-from-source).

## Quick start

### CLI

```bash
sfw-reconstruct path/to/stack.tif --output reconstruction.npz
```

Useful flags:

```
--sigma 0.015        # PSF sigma in [0, 1] units; auto-estimated when omitted
--lambda-scale 1e-4  # regularisation = scale x per-frame noise std
--max-spikes 160     # max Diracs per frame
--backend cpp        # cpp (default) | ceres
--n-frames 500       # subsample the stack
```

The output `.npz` contains `a` (amplitudes), `x` (positions, shape `(N, 2)`),
and `frame_idx` (per-spike source frame).

### Python

```python
import sfw
from sfw import render

# Per-frame solver, C++ backend. Grid = physical domain (origin + pixel pitch);
# the frame shape is read from the acquisition at call time.
run = sfw.create_runner(sfw.Grid.unit(Nx=256), sigma=0.015, backend="cpp")
result = run(acquisition, regul=1e-3)
# result.a, result.x, result.n_spikes, result.energy, ...

# Render the measure as a super-resolved image:
img = render.gaussian_image(result.a, result.x, N=1024, sigma=0.005)
```

#### Rectangular frames

`Ny != Nx` works, but mind the geometry: the pixel pitch is isotropic, so the
column (x) domain spans `[0, 1]` while the row (y) domain spans `[0, Ny/Nx]`.
Convert positions to pixels with `render.measure_to_pixels` (and render with
`gaussian_image(N=Nx, N_y=Ny)`) — a bare `y * Ny` squashes one axis and looks
like a transpose.

```python
import numpy as np
import sfw
from sfw import render

Ny, Nx = acquisition.shape  # (rows, cols), e.g. 128 x 256
run = sfw.create_runner(sfw.Grid.unit(Nx), sigma=0.01, backend="cpp")
result = run(acquisition, regul=1e-3)

# result.x columns are [y, x]; convert to pixels with the correct per-axis scale:
pos = np.array(result.x).reshape(result.n_spikes, 2)
rows, cols = render.measure_to_pixels(pos, Ny, Nx)  # handles the [0, Ny/Nx] y-domain

# Render at the native aspect ratio (N = width, N_y = height):
img = render.gaussian_image(result.a, result.x, N=4 * Nx, sigma=0.0025, N_y=4 * Ny)
```

`main.py` includes a runnable synthetic rectangular demo (no download required).

#### Amplitudes for fixed positions (convex step)

To refit only the amplitudes for a known set of positions — the SFW convex
step, `min_a ½‖Φ(a, x) − y‖² + λ‖a‖₁` with `x` held fixed — use
`create_amplitude_optimizer`. Handy for re-scoring a support after
moving/merging spikes or for warm-starting.

```python
import numpy as np
import sfw

opt = sfw.create_amplitude_optimizer(sfw.Grid.unit(Nx), sigma=0.01, backend="cpp")

x = np.array([[0.40, 0.60], [0.25, 0.30]])  # (K, 2), columns [y, x]
a, loss = opt(acquisition, x, regul=1e-3)  # a: (K,) amplitudes; loss: final objective
# opt(acquisition, x, regul, a0=my_init)      # optional warm start (default: ones)
```

Both backends (`backend="cpp"` / `"ceres"`) are supported, as is `psf=`. Pass
`nonneg=True` to clamp negative amplitudes to zero after the solve.

### napari plugin

```bash
napari            # then: Plugins -> SFW Reconstruction
```

The widget takes the active Image layer, runs SFW per frame, and adds two
Image layers with the reconstruction: a per-frame super-resolved stack that
follows the time slider, and a sum projection over all frames (hidden by
default).

## Astronomy / JWST PSF

`sfw.astro` (the `astro` extra) adapts the SFW pipeline to wide-field astronomy —
detecting stars/clumps in JWST images — and lets the C++ backend use the **real
instrument PSF** instead of an isotropic Gaussian.

```python
import sfw
from sfw import astro

img = astro.load_fits_image("crop.fits")  # FITS → normalised array
kernel = astro.jwst_psf_stpsf("F444W")  # real NIRCam PSF (via stpsf/WebbPSF)
# kernel = astro.jwst_psf_from_fits("PSF_F444W.fits")   # or an empirical FITS PSF

# Reconstruct with the true PSF (C++ backends only):
run = sfw.create_runner(
    sfw.Grid.unit(img.shape[1]), sigma=0.01, backend="cpp", psf=kernel
)
result = run(img, regul=8e-2)
```

Capabilities:

- **FITS I/O** — `load_fits_image`, `jwst_psf_from_fits`.
- **JWST PSF generation** — `jwst_psf_stpsf(filter, detector_position=…)` builds the
  field-of-view-dependent PSF with `stpsf` (formerly WebbPSF); point `STPSF_PATH`
  at the reference data directory.
- **Gaussian bridge** — `fit_gaussian_sigma` collapses any PSF to an effective σ
  for the Gaussian forward model (the cheap approximation).
- **True PSF in C++** — pass `psf=` to `sfw.create_runner` (cppoptlib/ceres) to
  convolve with an arbitrary kernel; gradients/certificate are PSF-agnostic, so
  there is no Gaussian assumption left in the forward model.
- **Field-dependent PSF** — `build_sigma_map` (σ interpolated across the detector)
  and `run_field_dependent(sigma_px_fn=… | psf_fn=…)` reconstruct patch-by-patch
  with the local PSF. Note: for stable optics (e.g. JWST F444W, σ varies ~±0.3%)
  a single PSF over the whole frame is both faster and more accurate — patching
  pays off only when the PSF genuinely varies across the field, or when the frame
  is too large to solve whole.

### Field-dependent PSF (patching)

When the PSF varies across the frame, reconstruct patch-by-patch with
`run_field_dependent`. You supply a callable that returns the local PSF at an
**image pixel** `(row, col)`; the helper tiles the image (`n_patch`), runs each
tile on the C++ backend with its local PSF, drops halo (`overlap`) detections,
and returns positions in **global pixel** coordinates.

```python
import sfw
from sfw import astro

img = astro.load_fits_image("large_cutout.fits")
Ny, Nx = img.shape

# Map an image pixel to the detector position the crop occupies, then ask stpsf
# for the PSF there. (Use the FITS WCS for a real frame; here a linear span.)
det_r0, det_r1, det_c0, det_c1 = 0, 2048, 0, 2048


def psf_at(row, col):
    det = (
        det_c0 + col / Nx * (det_c1 - det_c0),  # stpsf wants (x=col, y=row)
        det_r0 + row / Ny * (det_r1 - det_r0),
    )
    return astro.prepare_psf_kernel(
        astro.jwst_psf_stpsf("F444W", detector_position=det), size=41
    )


fr = astro.run_field_dependent(
    img, psf_fn=psf_at, regul=8e-2, n_patch=(2, 2), overlap=16
)
residual = img - astro.field_model_psf(fr, Ny, Nx)  # fr.a, fr.x (pixels), fr.n_spikes
```

The cheaper Gaussian variant takes `sigma_px_fn=(row, col) -> σ_pixels` instead
of `psf_fn` (often `build_sigma_map(...).at(det_row, det_col)`), and its residual
is `field_model` rather than `field_model_psf`. **Don't patch unless you must**:
for a near-constant PSF a single full-frame `create_runner(..., psf=kernel)` run
is faster *and* more accurate (patch seams through bright/crowded regions and
circular-FFT wrap of a large kernel in a small tile both degrade the result).

Runnable drivers live in `examples/astro/` (see its README):
`clump_reconstruction.py`, `compare_psf.py` (Gaussian σ vs JWST-fit σ),
`bench_custom_psf.py` (Gaussian vs true PSF — speed/accuracy), `compare_fov.py`
and `compare_psf_modes.py` (field-dependence).

## Building from source

You need a C++20 compiler (GCC 12+, Clang 14+, Apple Clang 15+). Eigen is
auto-fetched if not present; Ceres (optional, enables the Ceres backend) and
FFTW (optional, accelerates the forward operator) are detected from the
system:

```bash
# macOS:
brew install eigen ceres-solver fftw
# Debian/Ubuntu:
sudo apt install libeigen3-dev libceres-dev libfftw3-dev

pip install og-smlm
```

For local development on this repo:

```bash
uv sync --extra all --extra dev
make build       # editable install via scikit-build-core -> CMake
make test        # full pytest suite
make format && make lint
```

## Examples

`main.py` is a self-contained quickstart: SFW on one frame of the EPFL SMLM
benchmark plus a synthetic rectangular-frame demo (no download needed for the
latter).

`examples/astro/` holds the JWST drivers (require the `astro` extra) — see
`examples/astro/README.md`. `examples/napari_real_data.py` launches the napari
plugin on a stack.

## License

MIT.
