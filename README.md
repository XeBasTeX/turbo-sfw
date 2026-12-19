# Sliding Frank–Wolfe

This package finds point sources in blurred 2D images with the [Sliding
Frank–Wolfe algorithm](https://hal.science/hal-02361722) (SFW). Positions are
continuous: a source can be reported anywhere inside a pixel, not only at its
centre.

It was written for single-molecule localization microscopy (SMLM) and is also
used on astronomical images. The point spread function (PSF) is a Gaussian or a
2D stamp you supply. The solver is in C++, and you can call it from Python, from
the `sfw-reconstruct` command or from a napari plugin.

<p align="center">
  <img
    src="fig/smlm-100.png"
    alt="Super-resolved filaments crossing the field of view, reconstructed from 100 EPFL microscopy frames"
    width="100%"
  >
</p>

<p align="center">
  <em>Super-resolution reconstruction of the first 100 frames of the EPFL SMLM stack.
  The image combines 20,349 in-frame localizations weighted by their estimated
  amplitudes on a 1024 × 1024 grid.</em>
</p>

In short, the PyPI package is `og-smlm` and the Python module is `sfw`:

```bash
pip install og-smlm
sfw-reconstruct stack.tif --output reconstruction.npz
```

<!-- readme-test: skip -->
```python
import sfw
import tifffile

stack = tifffile.imread("stack.tif")  # (frames, rows, cols)
rec = sfw.reconstruct_stack(stack, sfw.GaussianPSF(sigma_px=1.5))
rec.to_pixels()  # (M, 2) sub-pixel [row, col] of every detection
```

**Contents:** [Installation](#installation) ·
[Quick start](#quick-start) ·
[Choosing the regularisation](#choosing-the-regularisation) ·
[Accuracy and speed](#accuracy-and-speed) ·
[How it works](#how-it-works) ·
[Custom PSFs](#custom-and-instrument-psfs) ·
[Coordinates](#coordinates) ·
[Limitations](#limitations) ·
[Building from source](#building-from-source)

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

A stack is a `(F, Ny, Nx)` NumPy array of camera frames, with an even number
of rows and of columns. `sfw.reconstruct_stack` runs the whole pipeline, as the
command line and napari plugin do. For each frame it removes the smooth
background (camera pedestal, illumination gradient, out-of-focus
autofluorescence), sets the regularisation `λ` from the residual noise level,
and solves:

```python
import sfw

psf = sfw.GaussianPSF(sigma_px=1.5)  # PSF width in camera pixels
rec = sfw.reconstruct_stack(stack, psf)

rec.a  # (M,) amplitudes, in the units of the stack
rec.positions  # (M, 2) [y, x] positions, in grid units
rec.frame_idx  # (M,) frame each detection comes from
rec.reguls  # (F,) λ applied to each frame
rec.stop_reasons  # frames per stop reason: "certificate", "stalled", "max_iter"

# Localizations in nm, here for 100 nm camera pixels
pixel_nm = 100.0
rows, cols = rec.to_pixels().T
y_nm, x_nm = rows * pixel_nm, cols * pixel_nm

# A super-resolved image, 8 times finer than the camera
image = sfw.render.splat(rec, sigma_px=0.3, upsample=8).sum(axis=0)
```

Each frame ends for one of three reasons:

| `stop_reason` | meaning | what to do |
|---|---|---|
| `"certificate"` | no position is worth another source at that `λ` (converged; most frames) | nothing |
| `"stalled"` | the next source would land on the same pixel again (converged) | check `max_eta`, the certificate maximum over `λ`: close to 1 is fine, well above 1 means sources were probably left out |
| `"max_iter"` | the solve was cut short | raise `max_iter` (default 160, which also caps the detections per frame) or `λ` |

Only detections centred on the frame's pixels are kept (see [Sources near the
edge](#sources-near-the-edge)).

If you don't know the PSF width, measure it on isolated spots, or check the
value you assume:

```python
sigma_px = sfw.estimate_psf_sigma(stack)  # median σ in pixels, or None
sfw.check_sigma(sfw.GaussianPSF(1.5), stack)  # warns if 1.5 px is > 20 % off
```

#### One frame

`sfw.prepare_frame` applies the same background removal and `λ` to one frame,
and a runner solves it:

```python
grid = sfw.Grid.unit(Nx=frame.shape[1])  # columns span [0, 1]
run = sfw.create_runner(grid, psf)

sub, lam = sfw.prepare_frame(frame, psf=psf)  # frame - background, λ
result = run(sub, lam)

# Or let the runner remove the background and estimate λ from the frame
result = run(frame)
result.regul  # the λ it estimated

result.n_spikes  # number of sources found
result.positions  # (n_spikes, 2) array of [y, x], in grid units
result.to_pixels()  # the same positions as [row, col] pixels
result.a  # amplitudes
result.converged  # False if max_iter stopped the solve
result = result.cropped()  # drop sources centred outside the frame
```

> [!WARNING]
> A numeric `λ`, as in `run(frame, 1e-3)`, solves the frame **as given**: no
> background is removed, and a camera pedestal is then explained with many
> spurious sources (on EPFL `MT0.N1.HD` the Jaccard index drops from 0.47 to
> 0.05). Pass a frame from `prepare_frame` or background-free synthetic data.
> `λ` is in the units of the frame: larger means fewer sources.

The result also holds the final energy, the signed dual-certificate maximum
divided by `λ` (`max_eta`, `<= 1` when converged) and the run time. Solver
settings go in `sfw.SolverOptions`, for example
`create_runner(grid, psf, options=sfw.SolverOptions(lbfgs_maxiter=100))`.

[`examples/quickstart.py`](examples/quickstart.py) runs this workflow end to
end on a simulated stack, with no download: it estimates the PSF width,
reconstructs the stack, scores it against the true positions, writes a CSV of
localizations in nm and saves a figure to `fig/quickstart.png`.

```bash
uv run python examples/quickstart.py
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
--lambda-scale 3     noise multiplier, or auto / certificate / ebic / cv
--regul auto         fixed λ or per-frame auto / certificate / ebic / cv
--max-iter 160       iteration cap per frame, which also caps the detections
--backend cpp        cpp (default) or ceres
--n-frames 500       reconstruct only the first 500 frames
--n-threads 0        worker threads; 0 uses all cores
```

`sfw-reconstruct --help` lists the coordinate and batching options. To read the
archive back:

<!-- readme-test: skip -->
```python
out = np.load("reconstruction.npz")
rows, cols = out["pixels"].T
```

### Choosing the regularisation

`λ` (`regul` on a `Runner`, `lambda_scale * noise_std` in `reconstruct_stack`)
trades false detections against missed dim sources. You can either keep the
stack default (`lambda_scale=3`, which maximised the Jaccard index on EPFL
`MT0.N1.HD`) or estimate `λ` from the data.

`lambda_scale` is measured at a PSF width of 1.5 px. For other widths `λ` is
scaled by `||h||_2 / ||h_1.5||_2`, where `h` is the unit-sum PSF stamp, so the
same `lambda_scale` gives the same false-alarm level at every width (see point 1
below). Binning EPFL 2×2 (σ ≈ 0.86 px) moves the best `lambda_scale` to 5 on the
old scale; the scaled default gives 5.25, which raises the Jaccard index at
100 nm from 0.47 to 0.53.

```python
# One frame: returns λ in the units of frame
lam = sfw.estimate_lambda(frame, psf)  # fast "certificate" default
lam = sfw.estimate_lambda(frame, psf, method="ebic")  # or "cv"
# Omitting regul subtracts the background, then estimates λ
rec = run(frame)

# A stack: calibrate lambda_scale on <= 10 sampled frames, then batch-solve in C++
scale = sfw.estimate_lambda_scale(stack, psf)
rec = sfw.reconstruct_stack(stack, psf, lambda_scale="auto")

# Or estimate λ independently on every frame
rec = sfw.reconstruct_stack(stack, psf, regul="certificate")
```

`"auto"` picks a method for you: `"certificate"` when `λ` is estimated per
frame (`estimate_lambda`, `regul="auto"`), and `"ebic"` when `lambda_scale` is
calibrated on sampled frames (`estimate_lambda_scale`, `lambda_scale="auto"`).
For one frame, `sfw.prepare_frame(frame, regul="ebic", psf=psf)` returns the
background-subtracted frame and its estimated `λ`.

From the command line, pass `--lambda-scale auto` (stack-calibrated) or
`--regul certificate` / `ebic` / `cv` (per-frame). In napari, click **Estimate
λ from image**.

If you have ground truth for a few frames of a new setup, scoring a sweep with
[`bench_epfl_gt.py`](examples/bench_epfl_gt.py) (`--tune`) remains the most
direct way to optimise for a specific matching radius.

<details>
<summary><strong>Why three estimators exist</strong> (details)</summary>

Testing against `MT0.N1.HD`, real high-density tubulin data
(`real_data_smlm.tif`) and synthetic benchmarks across PSF widths and noise
regimes showed three effects that a fixed multiple of the noise misses:

1. **PSF width and frame size (`method="certificate"`, default for one frame,
   ~1-2 ms).** SFW stops as soon as `max Φ*(y - Φm) <= λ`. Because the PSF
   stamp `h` is normalised to unit sum, uncorrelated pixel noise of standard
   deviation `σ_noise` has dual-space standard deviation `σ_noise * ||h||_2`,
   where `||h||_2 ≈ 1 / (2 * sqrt(π) * σ_px)` shrinks with the PSF width. With
   `σ_px = 3.5` px (oversampled cameras or JWST), an unscaled `3 * σ_noise`
   would sit above `35 σ` in dual space and miss `10 σ` sources altogether;
   `lambda_scale` therefore follows `||h||_2`. `"certificate"` goes further and
   sets `λ` to the `(1 - alpha)` excursion threshold (default `alpha=0.01`) of
   the 2D Gaussian random field `Φ*(noise)` via the Euler-characteristic
   approximation (Adler 1981; Worsley 1995), so false alarms on empty frames stay
   bounded across PSF widths and frame sizes.
2. **Deterministic 2D background removal + residual dual-noise floor (built into
   all three methods).** Subtracting only a scalar frame median leaves smooth
   autofluorescence halos and illumination gradients in the image; because
   `sum(h) = 1`, structure wider than the PSF passes through `Φ*` unattenuated
   while white noise shrinks by `||h||_2` (over `7x` inflation on
   `real_data_smlm.tif`, and a `10x` frame-to-frame swing in apparent pixel
   RMS as the halo bleaches). `estimate_background` therefore removes a 2D
   deterministic surface `bg.map` (a 25th-percentile opening at scale
   `>= 4 * max(σ_px, 2)` followed by masked normalised Gaussian smoothing over
   background inliers), collapsing the residual to white noise + point sources
   (`~1.0x` white dual noise on `MT0.N1.HD` and recovering the `~15`-count
   camera noise floor across `real_data_smlm.tif`). Any remaining sub-scale
   correlated ripple is caught by measuring the lower-tail spread `q50 - q16`
   of `Φ*(y - bg.map)` under iterative upper-tail clipping.
3. **Shot noise and PSF mismatch around bright sources (`method="ebic"` and
   `method="cv"`, ~15-20 ms/frame).** Background noise alone cannot tell how
   much Poisson/EMCCD shot noise or PSF model error surrounds a bright emitter:
   when an experimental PSF is approximated by a Gaussian, bright molecules
   leave residual rings that a pure-background threshold splits into satellite
   detections.
   - `"ebic"` (default for `estimate_lambda_scale`) solves a short log-spaced
     `λ` path above the certificate floor in one parallel `run_batch` call,
     refits unpenalised non-negative amplitudes, estimates local heteroscedastic
     variance from the finest-`λ` residual, and minimises Extended BIC (`3`
     continuous parameters `(a, y, x)` per source plus a support-search
     penalty).
   - `"cv"` estimates local heteroscedastic pixel variance from the 2D discrete
     Laplacian, splits the frame into independent views `y + z` and `y - z`
     (data fission), and picks the largest `λ` within one paired standard error
     of the minimum validation error.

</details>

### napari

With the `napari` extra installed, start napari and open
**Plugins → SFW Reconstruction**:

```bash
napari
```

The widget reconstructs the selected image layer (with buttons to estimate both
the PSF width `σ` and the regularisation scale `λ` from the image). It adds a
super-resolved stack, aligned with the input's time axis, and its sum. Start
with a few frames and click **Reconstruct**.

In a clone of this repository, `make napari` installs the extra through `uv`
and opens `data_smlm/real_data_smlm.tif` with the widget already docked.

## Accuracy and speed

Measured on the 500 test frames of the EPFL challenge dataset `MT0.N1.HD`
(simulated microtubules, experimental PSF, 64×64 pixels of 100 nm), with the
default settings and the PSF width estimated from the data:

| backend | Jaccard at 100 nm | Jaccard at 250 nm | challenge-style Jaccard | RMSE at 100 nm | time |
|---|---|---|---|---|---|
| `cpp` | 0.565 | 0.630 | 0.788 | 34 nm | 1.8 s |
| `ceres` | 0.564 | 0.627 | 0.784 | 34 nm | 1.6 s |

The time covers all 500 frames, background removal included, on a 12-core
Apple M2 Max. Detections are matched one-to-one to every true emitter within
the radius. The challenge-style score follows the challenge's own assessment
instead: it leaves out the 450 nm next to the border and the 25 % dimmest
activations, and matches within 250 nm. It is still not the challenge's tool,
so it is only roughly comparable with its leaderboard.
[`BENCHMARK.md`](BENCHMARK.md) explains how to reproduce the scores.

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

### Mathematical model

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

<!-- readme-test: skip -->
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

A `Grid` has a physical origin and a pixel pitch. `Grid.unit(Nx)` uses a pitch
of `1 / (Nx - 1)`, so columns span `[0, 1]`. Rows of an `(Ny, Nx)` image then
span `[0, Ny / Nx]`, so the row step, `Ny / (Nx (Ny - 1))`, equals the column
pitch only for square frames. Convert through the grid rather than by hand:

```python
rows, cols = result.to_pixels().T  # or grid.to_pixels(positions, (Ny, Nx))
positions = grid.from_pixels(np.column_stack([rows, cols]), (Ny, Nx))
sigma = grid.sigma_from_px(1.5, Nx)  # a PSF width in grid units
```

For physical units, convert pixels afterwards: `result.to_pixels() * pixel_nm`
gives `[y, x]` in nm, with the centre of the top-left pixel at 0. Solving
directly on a `Grid(origin=..., pitch=...)` in nm also works, but the solver
is better conditioned on the unit grid. A plain float given as the PSF is a
Gaussian width in grid units.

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

- Two sources closer than about 3 PSF widths are often reported as one, even
  without noise.
- The default `lambda_scale` was tuned on EPFL data, where a 2D Gaussian
  stands in for defocused spots. It is conservative on data that the model
  fits well: on simulated stacks with a matching PSF the best scale is nearer
  1, and `lambda_scale="auto"` finds many more dim sources.
- `GaussianPSF` is cut off at 4 sigma. Against an exact Gaussian this leaves
  up to 0.03 px of bias, for a spot cut by the frame edge.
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
