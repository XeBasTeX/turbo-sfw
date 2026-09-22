# Sliding Frank–Wolfe

This package reconstructs sparse point sources from blurred 2D images with the
[Sliding Frank–Wolfe
algorithm](https://hal.science/hal-02361722). Unlike a grid-based method, it
estimates source positions in continuous coordinates, so detections are not
restricted to pixel centres.

The solver was written for Single Molecule Localization Microscopy (SMLM), but
the imaging model is general. It supports an analytic Gaussian point spread
function (PSF) or a supplied 2D PSF kernel. The implementation is in C++ and is
exposed through Python, a command-line program, and an optional napari plugin.

The PyPI package is named `og-smlm`, while the Python module is named `sfw`:

```bash
pip install og-smlm
```

```python
import sfw
```

## How it works

In an image, each point source appears as a PSF rather than an ideal point. The
PSFs of nearby sources may overlap, and noise can obscure weak sources. SFW
builds a sparse model of the image by repeating four steps:

1. Find where adding a new source would best explain the residual.
2. Add that source at a continuous, sub-pixel position.
3. Refit the strengths of all sources.
4. Slide their positions together and remove negligible sources.

The result contains one coordinate and amplitude per recovered source. These
values can be analysed directly or rendered onto a grid at a chosen resolution.

<p align="center">
  <img
    src="fig/reconstruction.png"
    alt="A microscopy acquisition with detected molecules and its super-resolved reconstruction"
    width="100%"
  >
</p>

<p align="center">
  <em>Detections over a microscopy frame (left) and a rendering of the recovered
  measure (right).</em>
</p>

## Features

- Continuous 2D source positions
- Gaussian and user-supplied PSFs
- C++/pybind11 solver using cppoptlib L-BFGS, with an optional Ceres backend
- Python API, batch TIFF command-line interface, and napari plugin
- Background and PSF estimation, rendering, FITS I/O, and JWST helpers
- Rectangular images and configurable physical coordinates

## Installation

Python 3.12 or newer is required.

```bash
pip install og-smlm           # core solver
pip install 'og-smlm[napari]' # interactive napari plugin
pip install 'og-smlm[astro]'  # FITS and JWST helpers
pip install 'og-smlm[all]'    # all optional features
```

Pre-built wheels are available for Linux x86_64 and macOS arm64 on Python 3.12
and 3.13. The default `cpp` backend is available in all wheels. macOS wheels
also contain the optional `ceres` backend; on Linux, Ceres requires a
[source build](#building-from-source).

## Quick start

### Python

An acquisition is a 2D NumPy array. The grid describes its physical coordinate
system, while `sigma` describes the width of the Gaussian blur in the same
units.

```python
import sfw
from sfw import render

# A normalised coordinate system: x spans [0, 1].
grid = sfw.Grid.unit(Nx=acquisition.shape[1])
run = sfw.create_runner(grid, sigma=0.015, backend="cpp")

# Larger regularisation produces a sparser reconstruction.
result = run(acquisition, regul=1e-3)

print(result.n_spikes)  # number of recovered sources
print(result.x)         # positions, shape (N, 2), columns [y, x]
print(result.a)         # source amplitudes, shape (N,)

# Render the recovered measure at a higher resolution.
image = render.gaussian_image(
    result.a, result.x, N=1024, sigma=0.005
)
```

`result` also contains the final energy, dual-certificate maximum, and runtime.
To run a complete example with generated data:

```bash
uv run python main.py
```

### Command line

The CLI reconstructs every frame in a 2D or 3D TIFF and writes all recovered
sources to a compact NumPy archive:

```bash
sfw-reconstruct stack.tif --output reconstruction.npz
```

The output contains `a` (amplitudes), `x` (positions, shape `(N, 2)`), and
`frame_idx` (the source frame for each detection). Common options are:

```text
--sigma 0.015        PSF width in grid units; estimated when omitted
--lambda-scale 1e-4  regularisation relative to per-frame noise
--max-spikes 160     maximum recovered sources per frame
--backend cpp        cpp (default) or ceres
--n-frames 500       reconstruct only the first 500 frames
--n-threads 0        worker threads; 0 uses available hardware
```

Run `sfw-reconstruct --help` for coordinate-system and batching options.

### napari

After installing the `napari` extra, launch napari and choose
**Plugins → SFW Reconstruction**:

```bash
napari
```

The widget reconstructs the active image layer. It adds a super-resolved stack
and a sum projection while keeping the time axis aligned with the input.

## Mathematical model

SFW represents the unknown scene as a finite measure

```math
m = \sum_k a_k\,\delta_{x_k},
```

where each `x_k` is a continuous position and each `a_k` is its amplitude. It
then approximately solves the Beurling LASSO problem

```math
\min_m \frac{1}{2}\lVert \Phi m-y\rVert_2^2 + \lambda\lVert m\rVert_{TV}.
```

Here `y` is the measured image, `Φ` is the imaging model (typically convolution
by a PSF), and the total-variation penalty favors a small number of sources.
Frank–Wolfe proposes new atoms from the dual certificate; the *sliding* step
jointly refines their continuous positions and amplitudes.

For the derivation and convergence results, see Denoyelle, Duval, Peyré, and
Soubies, [The Sliding Frank-Wolfe Algorithm and its Application to
Super-Resolution Microscopy](https://hal.science/hal-02361722).

## Custom and instrument PSFs

Pass a 2D PSF kernel to use measured or simulated optics instead of the
analytic Gaussian model. The kernel must use the same pixel scale as the
acquisition.

```python
import sfw

grid = sfw.Grid.unit(image.shape[1])
run = sfw.create_runner(
    grid,
    sigma=0.01,  # still used for the default merge distance
    backend="cpp",
    psf=psf_kernel,
)
result = run(image, regul=8e-2)
```

The `sfw.astro` module adds FITS loading and instrument-aware helpers. With the
`astro` extra installed, a JWST example looks like this:

```python
import sfw
from sfw import astro

image = astro.load_fits_image("crop.fits")
psf = astro.jwst_psf_stpsf("F444W")

run = sfw.create_runner(
    sfw.Grid.unit(image.shape[1]), sigma=0.01, psf=psf
)
result = run(image, regul=8e-2)
```

For spatially varying optics, `astro.run_field_dependent` tiles the image and
accepts either a local PSF function or a local Gaussian-width function. If the
optics are effectively constant, use one full-frame PSF. This is faster and
avoids tile-boundary artifacts. Runnable astronomy examples are in
[`examples/astro`](examples/astro/README.md).

## Working with coordinates

`Grid` stores a physical origin and an isotropic pixel pitch. `Grid.unit(Nx)`
uses a pitch of `1 / (Nx - 1)`, so columns span `[0, 1]`. For a rectangular
`(Ny, Nx)` image, rows consequently span `[0, (Ny - 1) / (Nx - 1)]`.

Use the conversion helpers instead of multiplying both axes independently:

```python
import numpy as np
from sfw import render

positions = np.asarray(result.x).reshape(result.n_spikes, 2)
rows, cols = render.measure_to_pixels(positions, Ny, Nx)

super_resolved = render.gaussian_image(
    result.a,
    result.x,
    N=4 * Nx,
    N_y=4 * Ny,
    sigma=0.0025,
)
```

To work directly in physical units, construct `Grid(origin=..., pitch=...)`.

## Refit amplitudes at fixed positions

The convex amplitude step is also available on its own. This is useful after
moving or merging sources, for scoring a known support, or for warm starts.

```python
import numpy as np
import sfw

grid = sfw.Grid.unit(Nx)
optimize = sfw.create_amplitude_optimizer(grid, sigma=0.01)

positions = np.array([[0.40, 0.60], [0.25, 0.30]])  # columns [y, x]
amplitudes, loss = optimize(acquisition, positions, regul=1e-3)

# Optional initial amplitudes: optimize(acquisition, positions, 1e-3, a0=guess)
```

Both native backends and custom PSFs are supported. Pass `nonneg=True` when
creating the optimizer to clamp negative amplitudes after the solve.

## Building from source

You need a C++20 compiler (GCC 12+, Clang 14+, or Apple Clang 15+). Eigen is
fetched automatically when it is not installed. Ceres and FFTW are optional;
FFTW accelerates the forward operator.

```bash
# macOS
brew install eigen ceres-solver fftw

# Debian / Ubuntu
sudo apt install libeigen3-dev libceres-dev libfftw3-dev

pip install --no-binary og-smlm og-smlm
```

For development in this repository:

```bash
uv sync --extra all --extra dev
make build
make format
make lint
make test
```

See [`BENCHMARK.md`](BENCHMARK.md) for performance notes and
[`CHANGELOG.md`](CHANGELOG.md) for release history.

## License

[MIT](LICENSE)
