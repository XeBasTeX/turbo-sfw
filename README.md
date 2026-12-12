# Sliding Frank–Wolfe

This package finds point sources in blurred 2D images with the [Sliding
Frank–Wolfe algorithm](https://hal.science/hal-02361722) (SFW). Positions are
continuous: a source can be reported anywhere inside a pixel, not only at its
centre.

It was written for single-molecule localization microscopy (SMLM) and is also
used on astronomical images. The point spread function (PSF) is a Gaussian or a
2D stamp you supply. The solver is in C++, and you can call it from Python, from
the `sfw-reconstruct` command or from a napari plugin.

The PyPI package is `og-smlm` and the Python module is `sfw`:

```bash
pip install og-smlm
```

```python
import sfw
```

## How it works

Each source shows up in the image as a copy of the PSF. Nearby copies overlap,
and noise hides the weak ones. SFW builds the list of sources one at a time.
Each iteration:

1. finds the position where a new source would explain the most of what the
   current sources leave unexplained;
2. adds a source there, at a sub-pixel position;
3. refits the amplitudes of all sources;
4. moves all positions and amplitudes together to reduce the misfit, and drops
   sources whose amplitude reaches zero.

It stops when no position is worth a new source at the chosen regularisation,
when a new source would land on the same pixel as the previous one, or after
`max_iter` iterations. The output is one position and one amplitude per source.
You can use these directly or render them on a finer grid.

<p align="center">
  <img
    src="fig/reconstruction.png"
    alt="A microscopy acquisition with detected molecules and its super-resolved reconstruction"
    width="100%"
  >
</p>

<p align="center">
  <em>Detections over a microscopy frame (left) and a rendering of the recovered
  sources (right).</em>
</p>

## Installation

Python 3.12 or newer is required.

```bash
pip install og-smlm           # solver, Python API and command line
pip install 'og-smlm[napari]' # napari plugin
pip install 'og-smlm[astro]'  # FITS loading and JWST PSFs
pip install 'og-smlm[all]'    # everything above
```

There are pre-built wheels for Linux x86_64 and macOS arm64, on Python 3.12 and
3.13. They all include the default `cpp` backend. The macOS wheels also include
the `ceres` backend. On Linux, Ceres needs a [source
build](#building-from-source).

## Quick start

### Python

An acquisition is a 2D NumPy array with an even number of rows and of
columns. The grid sets the coordinates that positions are reported in. The PSF
is given in pixels.

```python
import sfw

# Columns span [0, 1].
grid = sfw.Grid.unit(Nx=acquisition.shape[1])
run = sfw.create_runner(grid, sfw.GaussianPSF(sigma_px=1.5), backend="cpp")

# A larger regularisation gives fewer sources.
result = run(acquisition, regul=1e-3)

result.n_spikes  # number of sources found
result.positions  # (n_spikes, 2) array of [y, x], in grid units
result.to_pixels()  # the same positions as [row, col] pixels
result.a  # amplitudes
result.converged  # False if max_iter stopped the solve

# Render the sources on a grid four times finer than the acquisition.
image = sfw.render.splat(result, sigma_px=0.4, upsample=4)
```

The result also has the final energy, the stop reason (`"certificate"`,
`"stalled"` or `"max_iter"`) and the run time. Solver settings go in
`sfw.SolverOptions`, for example
`create_runner(grid, psf, options=sfw.SolverOptions(lbfgs_maxiter=100))`.

Camera frames need their background removed first. `sfw.reconstruct_stack`
does that for each frame of a stack and sets the regularisation from each
frame's noise level:

```python
rec = sfw.reconstruct_stack(stack, sfw.GaussianPSF(1.5))
rec.a, rec.positions, rec.frame_idx  # all detections; amplitudes in data units
```

To handle one frame yourself, `sfw.prepare_frame(frame)` returns the
background-subtracted frame and the regularisation the stack pipeline would
use.

`main.py` runs a complete example on generated data:

```bash
uv run python main.py
```

### Command line

`sfw-reconstruct` removes the background from each frame of a 2D or 3D TIFF,
reconstructs it, and writes every detection to a NumPy archive:

```bash
sfw-reconstruct stack.tif --output reconstruction.npz
```

The archive holds `a` (amplitudes, in the units of the input), `x` (positions
in grid units, shape `(N, 2)`), `pixels` (the same positions as `[row, col]`)
and `frame_idx` (the frame each detection came from). The main options:

```text
--sigma-px 1.5       PSF width in pixels; estimated from the data if omitted
--lambda-scale 3     regularisation, as a multiple of each frame's noise
--max-iter 160       iteration cap per frame, which also caps the detections
--backend cpp        cpp (default) or ceres
--n-frames 500       reconstruct only the first 500 frames
--n-threads 0        worker threads; 0 uses all cores
```

`sfw-reconstruct --help` lists the coordinate and batching options.

### Choosing the regularisation

`--lambda-scale` (`lambda_scale` in `sfw.reconstruct_stack` and in the napari
widget) trades false detections against missed dim molecules. The default, 3,
gave the best Jaccard index on the EPFL `MT0.N1.HD` dataset. Other data may
need another value. If you can annotate a few frames, adapt
[`bench_epfl_gt.py`](examples/bench_epfl_gt.py) to score a range of values on
them. If not, raise it when you see spurious detections and lower it when
visible molecules are missed.

### napari

With the `napari` extra installed, start napari and open
**Plugins → SFW Reconstruction**:

```bash
napari
```

The widget reconstructs the selected image layer. It adds a super-resolved
stack, aligned with the input's time axis, and its sum.

## Accuracy and speed

Measured on the 500 test frames of the EPFL challenge dataset `MT0.N1.HD`
(simulated microtubules, experimental PSF, 64×64 pixels of 100 nm), with the
default settings and the PSF width estimated from the data:

| backend | Jaccard at 100 nm | Jaccard at 250 nm | RMSE at 100 nm | time |
|---|---|---|---|---|
| `cpp` | 0.473 | 0.566 | 41 nm | 2.4 s |
| `ceres` | 0.480 | 0.572 | 40 nm | 2.0 s |

The time covers all 500 frames, background removal included, on a 12-core
Apple M2 Max. Detections are matched one-to-one to the ground truth within the
radius, so the scores are not comparable with the challenge leaderboard, which
uses its own tool. [`BENCHMARK.md`](BENCHMARK.md) explains how to reproduce
them.

## Mathematical model

SFW describes the scene as a finite sum of point sources:

```math
m = \sum_k a_k\,\delta_{x_k},
```

where `x_k` is a continuous position and `a_k` its amplitude. It approximately
solves the Beurling LASSO problem

```math
\min_m \frac{1}{2}\lVert \Phi m-y\rVert_2^2 + \lambda\lVert m\rVert_{TV}.
```

Here `y` is the image, `Φ` the imaging model (convolution with the PSF), and the
total-variation norm, the sum of the `|a_k|`, keeps the number of sources small.
Frank–Wolfe adds sources where the dual certificate peaks. The sliding step
then moves positions and amplitudes together.

The derivation and convergence results are in Denoyelle, Duval, Peyré and
Soubies, [The Sliding Frank-Wolfe Algorithm and its Application to
Super-Resolution Microscopy](https://hal.science/hal-02361722).

## Custom and instrument PSFs

`sfw.KernelPSF` takes a 2D stamp of a measured or simulated PSF. The stamp must
have the same pixel size as the image, and may be larger than it. It is
normalised to unit sum. Its Gaussian width, used for the default merge
distance, is fitted from the stamp unless you pass `sigma_px`.

```python
import sfw

grid = sfw.Grid.unit(image.shape[1])
run = sfw.create_runner(grid, sfw.KernelPSF(psf_stamp), backend="cpp")
result = run(image, regul=8e-2)
```

`sfw.astro` loads FITS images and builds JWST PSFs. With the `astro` extra
installed:

```python
import sfw
from sfw import astro

image = astro.load_fits_image("crop.fits")
psf = sfw.KernelPSF(astro.jwst_psf_stpsf("F444W"))

run = sfw.create_runner(sfw.Grid.unit(image.shape[1]), psf)
result = run(image, regul=8e-2)
```

The solver uses one PSF for the whole frame. When the PSF changes across the
field, `astro.run_field_dependent` cuts the image into tiles and solves each
with its own PSF, given as a function of position (a stamp or a Gaussian
width). If the PSF barely changes, one full-frame solve is faster and has no
seams between tiles. [`examples/astro`](examples/astro/README.md) has runnable
astronomy examples.

## Coordinates

A `Grid` has a physical origin and one pixel pitch for both axes.
`Grid.unit(Nx)` uses a pitch of `1 / (Nx - 1)`, so columns span `[0, 1]`. Rows
of an `(Ny, Nx)` image then span `[0, (Ny - 1) / (Nx - 1)]`.

Convert through the grid, so both axes use the same pitch:

```python
rows, cols = result.to_pixels().T  # or grid.to_pixels(positions, (Ny, Nx))
positions = grid.from_pixels(np.column_stack([rows, cols]), (Ny, Nx))
sigma = grid.sigma_from_px(1.5, Nx)  # a PSF width in grid units
```

For physical units, build `Grid(origin=..., pitch=...)` yourself. A plain float
given as the PSF is a Gaussian width in these grid units.

### Sources near the edge

The model treats everything outside the frame as zero, so a source near one
edge is fitted without interference from the opposite edge. Sources may lie up
to two PSF widths outside the frame, to account for light that a source just
outside spills in. `result.in_frame()` marks the ones whose centre is on the
frame's pixels; `reconstruct_stack`, the command line and napari keep only
those.

## Refitting amplitudes at fixed positions

The amplitude step of SFW is available on its own, for example to rescore a
known set of positions or after moving or merging sources:

```python
import numpy as np
import sfw

grid = sfw.Grid.unit(Nx)
optimize = sfw.create_amplitude_optimizer(grid, sfw.GaussianPSF(1.5))

positions = np.array([[0.40, 0.60], [0.25, 0.30]])  # [y, x]
amplitudes, loss = optimize(acquisition, positions, regul=1e-3)

# Start from known amplitudes: optimize(acquisition, positions, 1e-3, a0=guess)
```

It works with both backends and with custom PSFs. `nonneg=True` sets negative
amplitudes to zero after the solve.

## Limitations

- Between pixel centres the PSF is interpolated bilinearly. Without noise and
  with a 1.5 px Gaussian, positions are off by about 0.03 px inside the frame,
  but by up to 0.35 px for a spot cut by the frame edge.
- A source centred just outside the frame is usually reported on the last row
  or column, not at its true position.
- One solve uses one PSF. See `astro.run_field_dependent` above for PSFs that
  vary across the field.
- Frames must have an even number of rows and of columns. Crop or pad an odd
  frame by one pixel.

## Building from source

You need a C++20 compiler (GCC 12+, Clang 14+ or Apple Clang 15+). Eigen is
downloaded if it is not installed. Ceres and FFTW are optional. Without FFTW,
the full-frame convolutions (the dual certificate and rendering) use the
bundled kissfft, which is slower.

```bash
# macOS
brew install eigen ceres-solver fftw

# Debian / Ubuntu
sudo apt install libeigen3-dev libceres-dev libfftw3-dev

pip install --no-binary og-smlm og-smlm
```

To work on this repository:

```bash
uv sync --extra all --extra dev
make build
make format
make lint
make test
```

Release notes are in [`CHANGELOG.md`](CHANGELOG.md).

## License

[MIT](LICENSE)
