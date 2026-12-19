# Changelog

All notable changes to this project will be documented in this file. The
format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
the project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

Reconstructions change in this release, so re-run stacks instead of comparing
them with earlier output. On the EPFL `MT0.N1.HD` dataset (500 held-out frames,
Jaccard index at 100 nm) the CLI and napari pipeline went from 0.05 to 0.56,
with about 10 iterations per frame instead of 160.

### Python API

The public API is built around a few typed objects. The v0.1 call forms are
removed rather than deprecated (see below).

- PSFs are objects. `sfw.GaussianPSF(sigma_px)` and `sfw.KernelPSF(stamp,
  sigma_px=None)` replace the `sigma=` / `psf=` pair. Widths are in pixels, so
  they no longer depend on the grid. A bare float is still accepted as a
  Gaussian width in grid units. `KernelPSF` normalises the stamp and fits its
  width when none is given.
- Every backend returns `sfw.Reconstruction`: read-only `a` and `(K, 2)`
  `positions` arrays, `grid`, `shape`, `converged`, `to_pixels()`,
  `in_frame()`, and pickling. `SFWResult` is now private.
- `create_runner(grid, psf, *, backend, max_iter, options)` returns a `Runner`
  with `__call__` and `run_batch`. Solver settings moved to `sfw.SolverOptions`
  (`lbfgs_maxiter`, `tol`, `merge_dist_px`, `line_search`, `lbfgs_memory`,
  `dtype`), which rejects settings the chosen backend cannot apply instead of
  ignoring them.
- `create_amplitude_optimizer(grid, psf, *, backend, nonneg, options)`.
- Stack results are in data units. `reconstruct_stack` amplitudes and `reguls`
  were relative to the stack maximum; they now match the input, as does the
  CLI's `a`. `StackReconstruction` gains `positions`, `grid`, `shape` and
  `to_pixels()`, and keeps the per-frame `results`.
- `reconstruct_stack(..., regul=...)` fixes λ (or estimates it per frame when
  given `"auto"`, `"certificate"`, `"ebic"` or `"cv"`), `lambda_scale="auto"`
  calibrates the noise multiplier on a sample of frames, and
  `sfw.prepare_frame(frame, lambda_scale=None, *, regul=None, psf=None)`
  exposes the pipeline's per-frame preprocessing with the same two choices.
- `Reconstruction.regul` is the λ a frame was solved with, including the
  estimate after `run(frame)`; `scaled()` scales it with the amplitudes.
- Every `sfw.render` function takes a reconstruction (a `Reconstruction`, a
  `StackReconstruction` or a list of them) and widths in source pixels:
  `gaussian_image(rec, *, sigma_px, upsample=1)`,
  `save_super_resolved(rec, path, *, sigma_px, upsample=4, cmap)` and
  `plot_overlay(rec, acquis=None, *, ax, title, origin="upper")`, as `splat`
  already did. The `(a, x, N=..., sigma=..., extent=...)` forms are removed.
  The overlay is drawn in source pixels, over `imshow(acquis, origin=origin)`,
  with marker sizes relative to the brightest atom.
- `sfw.estimate_lambda(frame, psf, *, method=...)` and
  `sfw.estimate_lambda_scale(frames, psf, ...)` choose λ from the data;
  `Runner(frame)` and `astro.run_field_dependent(image, ...)` also estimate λ
  automatically when `regul` is omitted.
- `Grid.to_pixels`, `Grid.from_pixels` and `Grid.sigma_to_px` convert between
  grid units and pixels for any frame shape.
- `sfw.render.splat(result, sigma_px=..., upsample=...)` renders any result
  type; `render.upsampled_pixel_size` gives its pixel size in source pixels.
- `check_sigma(psf, frames, *, rtol)` returns a `SigmaCheck` and warns instead
  of printing. `estimate_psf_sigma` accepts a frame, a stack or a list.
- `sfw.astro` is imported on first use, and `fit_gaussian_sigma` moved to
  `sfw.psf` (still importable from `sfw.astro`).
- CLI: `--sigma-px` (pixels) next to `--sigma` (grid units), `--max-iter`,
  `--regul` and automatic modes (`auto`, `certificate`, `ebic`, `cv`) for
  `--lambda-scale` and `--regul`, and a `pixels` array in the output.
- napari widget: the PSF width is set in pixels, the cap is `max_iter`, and an
  "Estimate λ from image" button calibrates `lambda_scale` alongside
  "Estimate σ from image". A `ReconstructWidget` class holds the run state,
  which used to be module-level globals shared by every widget.

Removed: `create_runner(Ny, Nx, gauche, droit, sigma)` and the same form of
`create_amplitude_optimizer` (use `Grid.from_bounds(first, last, Nx)` and a
PSF), the `max_spikes=` keyword (use `max_iter=`), loose solver keywords such
as `lbfgs_maxiter=` (use `options=SolverOptions(...)`), `Reconstruction.x` and
`StackReconstruction.x` (use `positions`), unpacking or indexing
`BackgroundEstimate` as a `(level, noise_std)` tuple (use the attributes),
`astro.sigma_px_to_norm` (use `GaussianPSF(sigma_px)`), the `gauche=` /
`droit=` keywords of `astro.gaussian_forward`, `astro.psf_forward` and
`astro.dual_certificate` (pass `grid=`, default `Grid.unit(Nx)`),
`render.measure_to_pixels` (use `Grid.to_pixels`), the CLI's
`--max-spikes`, `--gauche` and `--droit` (use `--max-iter`, `--origin` and
`--pitch`), and `check_sigma(float)`: a bare float there meant pixels, while
every other entry point reads it as grid units; pass `GaussianPSF(sigma_px)`.
`Grid.from_bounds` names its arguments `first` and `last` (the first and last
column-centre coordinates) instead of `gauche` and `droit`.

The native extensions' `nIter` keyword is now `n_iter`, they reject unknown
keywords, and `render_splat_batch` is replaced by `render_splat`. The Ceres
extension takes `line_search`, like the cpp one, instead of
`line_search_interpolation`. Both expose `default_tol`, `line_searches`,
`fixed_lbfgs_memory` and `supports_float32`, which `SolverOptions` validates
against. The extensions are private, so this only affects code that imported
them directly.

### Changed

- `SolverOptions(adaptive_seed=True)` is the default. When the certificate
  peaks on the same pixel twice in a row, the solver retries once per frame
  instead of stopping, and new sources start at their optimal amplitude. A
  source wider than the PSF used to end the solve `"stalled"` after a few
  atoms, with `max_eta` near 3: one 216 × 216 JWST tile went from 2 to 44
  clumps. On EPFL `MT0.N1.HD` the scores barely move (Jaccard at 100 nm 0.566
  to 0.565 with `cpp`, 0.565 to 0.564 with `ceres`), and 454 instead of 428
  frames end certified. Pass `adaptive_seed=False` for the old rule.
- `lambda_scale` (the default included) now scales `λ` with the PSF's `‖h‖₂`
  relative to a 1.5 px Gaussian, so it keeps the same false-alarm level at
  every PSF width. Results at 1.5 px are unchanged; narrower PSFs get a larger
  `λ` and wider ones a smaller `λ`. On EPFL binned 2×2 (σ ≈ 0.86 px), the
  default's Jaccard index at 100 nm rises from 0.47 to 0.53. `estimate_lambda_scale`
  returns scales in the same units. `prepare_frame` applies the factor only
  when given `psf`.
- CLI: an invalid value (`--n-frames 0`, `--regul nan`, ...) is reported by
  argparse, with exit code 2, before the stack is loaded. `--lambda-scale` now
  also rejects infinite values.
- `main.py` moved to `examples/quickstart.py`.
- `astro.jwst_psf_stpsf` no longer looks for a `stpsf-data/` directory next to
  the source checkout; set `$STPSF_PATH` or pass `stpsf_data_dir`.
- `StackReconstruction.results` and `FrameBatch.results` are tuples.
- The CLI, napari plugin, `prepare_frame`, `estimate_psf_sigma` and
  `estimate_lambda` now subtract a smooth 2-D deterministic background surface
  (`BackgroundEstimate.map`, estimated via a PSF-scaled 25th-percentile opening
  and masked normalised Gaussian smoothing) instead of a single scalar frame
  median. Smooth illumination gradients and out-of-focus autofluorescence halos
  are removed before solving and no longer inflate `noise_std` or `λ`.
- With automatic `λ` (`regul` omitted or a method name), `Runner` and
  `run_batch` subtract the background and solve that frame, so a camera
  pedestal is not fitted with atoms. A numeric `regul` solves the frame as
  given.
- New stopping rule. The certificate is signed, since amplitudes are
  non-negative, and the loop also stops when a new atom would land on the
  previous one's pixel. See `Reconstruction.stop_reason`. The old
  `|eta| < 1` test could freeze on a negative residual peak and block later
  sources, and almost never fired.
- The default `lambda_scale` is now 3 instead of 1e-4. The old value only gave
  usable results because of that freeze; do not keep it with this release.
- The data term is evaluated around each atom with its PSF stamp, not with a
  full-frame FFT. Solves are about 20 % faster on the EPFL benchmark. The
  Gaussian PSF is cut off at 4 sigma, where it is below 4e-4 of its peak. The
  NumPy models in `sfw.astro` (`gaussian_forward`, `psf_forward`,
  `dual_certificate` and others) match the C++ model.
- Dependencies: `scipy` is declared; the unused `scikit-image` and `tqdm` are
  dropped.
- `pyproject.toml` uses a PEP 639 SPDX license (`"MIT"` with
  `license-files`), takes its version from the git tag through
  `setuptools-scm`, and lists the author email and the `Repository` and
  `Changelog` URLs.
- The napari backend menu disables the Ceres entry by its value, not its
  label, so renaming the entry cannot make it fall back to `cpp` unnoticed.
- README: the `create_runner` example uses `Ny, Nx` instead of `N_ech`, the
  required C++ standard is C++20, and Linux wheels are documented as shipping
  without Ceres.

### Added

- `examples/bench_epfl_gt.py` also reports a challenge-style score, which
  follows the 2016 challenge's assessment (450 nm border, 75 % brightest
  activations, 250 nm radius).
- `sfw.estimate_lambda` and `sfw.estimate_lambda_scale` (`sfw.regularization`):
  automatic regularisation selection via dual-certificate Gaussian-field
  excursion calibration (`"certificate"`, with lower-tail dual noise estimation
  for correlated backgrounds), parallel-path Extended BIC (`"ebic"`), and
  heteroscedastic data-fission cross-validation (`"cv"`).
- `sfw.reconstruct_stack` and `sfw.iter_reconstruct_stack`, the pipeline the
  CLI and napari plugin share, and `sfw.DEFAULT_LAMBDA_SCALE`.
- `stop_reason` on results: `"certificate"`, `"stalled"` or `"max_iter"`.
- `sfw.create_amplitude_optimizer(...)`: the amplitude step of SFW on its own,
  for positions you supply. It minimises `½‖Φ(a, x) − y‖² + λ‖a‖₁` over the
  amplitudes and returns `(a, loss)`, with an optional `a0` starting point and
  a `nonneg` flag. Both C++ backends implement it.
- `examples/bench_epfl_gt.py`, which scores reconstructions against the EPFL
  ground truth.
- `SFW_WITH_FFTW` CMake option, and a CI job that tests the kissfft fallback.
- `LICENSE` file (MIT) and `CHANGELOG.md`.
- `py.typed` marker, so type checkers read the bundled `.pyi` stubs for
  `_cpp_sfw` and `_cpp_sfw_ceres`.
- A PyPI publish job in the wheel workflow, using Trusted Publishing.

### Fixed

- Reconstructions are reproducible: the same input gives the same result, bit
  for bit, on every run and for any `n_threads`. FFTW plans were chosen by
  timing (`FFTW_MEASURE`), so runs and threads could get plans that rounded
  differently, and on the EPFL `MT0.N1.HD` frames the Jaccard index moved by
  about 0.003 between runs. Plans are now chosen without timing
  (`FFTW_ESTIMATE`), which is no slower on 64×64 frames.
- `GaussianPSF(None)`, as happens when `estimate_psf_sigma` finds no isolated
  spots, raises a `TypeError` that says so, instead of a NumPy ufunc error.
  Strings, booleans and arrays are rejected too; NumPy scalars are stored as
  plain floats, so the PSF stays hashable.
- The forward model is smooth in the atoms' positions. A `GaussianPSF` is the
  Gaussian evaluated at each atom's position, with no interpolation; a
  `KernelPSF` is the kernel's cubic B-spline interpolant, which passes through
  its samples and keeps an atom's flux equal to its amplitude. The bilinear
  interpolation they replace had a kink at every pixel centre, where the joint
  step stopped: atoms ended on pixel centres, and frames ended `"stalled"`
  with `max_eta` above 1. On the EPFL `MT0.N1.HD` frames Jaccard at 100 nm goes
  from 0.532 to 0.563, precision from 0.82 to 0.87, RMSE from 37 to 34 nm, and
  440 of 500 frames end certified instead of none, in 2.3 s instead of 3.2 s.
  Position errors drop by 30 to 50 % on simulated Gaussian data, and by
  almost two thirds with non-Gaussian kernels; a spot cut by the frame edge is now off by at most
  0.03 px instead of 0.4 px; and both backends find a source centred just
  outside the frame. The NumPy models in `sfw.astro` and the `λ` estimators
  use the same model (`sfw._model`).
- cppoptlib uses its conservative stopping tolerances, and `lbfgs_maxiter`
  defaults to 200 instead of 50: its default plateau test stopped the joint
  step before the atoms settled (180 instead of 436 certified EPFL frames).
- `"ebic"` breaks ties between `λ` values that give the same fit towards the
  smallest. It used to pick among them by rounding error, so its choice did not
  scale with the data.
- New atoms are inserted at the dual certificate's sub-pixel maximum (a
  parabola through the peak pixel and its neighbours). They were inserted at
  `pixel / N` instead of the model's `pixel / (N - 1)`, up to almost a pixel
  off at the far edges, and when that offset is corrected they land exactly on
  pixel centres, where the bilinear model's kink often stops the joint step.
  Either way the certificate kept peaking at the same pixel and the frame
  ended `"stalled"` with `max_eta` well above 1 (82 % of stalled EPFL
  `MT0.N1.HD` frames above 1.05, now 26 %). Jaccard at 100 nm goes from 0.498
  to 0.532 (cpp) and from 0.512 to 0.537 (ceres), RMSE from 40 to 37 nm, at
  about 18 instead of 13 iterations per frame.
- Background and `λ` estimation: halos covering a small part of the frame are
  no longer flattened to a constant; `noise_std` no longer collapses to zero on
  low-count or zero-clipped frames; a very bright source no longer raises `λ`
  until faint ones are missed; `estimate_psf_sigma` accepts NaN-masked pixels;
  float32 runners can use `"ebic"` and `"cv"`; and the napari "Estimate λ"
  button no longer freezes the viewer.
- The Ceres backend could stop its joint step before the atoms had settled and
  return a spurious low-amplitude atom (seen on Linux). Its
  `function_tolerance` is now 1e-8 instead of the Ceres default of 1e-6, which
  makes it about 30% slower on the EPFL `MT0.N1.HD` test frames.
- Edge bias. The forward model convolved circularly, so a PSF tail wrapped
  across the frame and pulled sources near an edge inward: by half a pixel at
  1 px from the edge (sigma = 1.5 px), and by a full pixel on the last column.
  The convolution is now linear: the frame sits in a zero border and the misfit
  is measured on the frame only.
- Atoms may now sit up to 2 PSF sigmas outside the frame, to explain light that
  a source just outside spills in. `Reconstruction.in_frame()` marks the ones
  on the frame's pixels, and `reconstruct_stack`, and so the CLI and napari,
  keep only those.
- `KernelPSF` stamps may be larger than the frame.
- Atoms sliding past the frame edge kept a non-zero position gradient from the
  clamped PSF lookup. It is now zero outside the atom domain, and unit
  coordinates are clamped when unpacked.
- Two custom PSFs of the same shape could share a cached spectrum. The cache
  now compares kernel contents.
- Ceres: `lbfgs_memory <= 0` and other invalid solver options are rejected
  before solving, and the solver state is updated every iteration.
- napari: rendered layers were scaled by `1/q`, which put them up to most of a
  pixel off the source at the far edge. Frames are now sliced before loading,
  and multiscale layers are solved on their full-resolution level.
- `render.plot_overlay` stretched rectangular frames.
- The CLI validates `--n-frames`, `--max-iter` and `--n-threads`, and
  `reconstruct_stack` takes an explicit `scale=`.
- The kissfft fallback, used by source builds without FFTW, returned wrong
  images and read out of bounds in its inverse transform.
- An exception on a batch worker thread, such as a rejected PSF, aborted the
  Python process. It now raises in the caller.
- A rejected PSF left the thread's solver cache inconsistent, so the next solve
  on that thread could use a mismatched FFT plan.
- FFTW plans were destroyed without a lock, and each extension had its own lock
  over the same planner. Plan calls now share one process-wide lock.
- Wheels are smoke-tested again before release: `CIBW_TEST_SKIP` had disabled
  the test.
- `make format-cpp-check` no longer fails in the public repository, which has
  no `experiments/` directory.

## [0.1.0] — 2026-06-08

Initial release.

- Sliding Frank-Wolfe SMLM reconstruction with a C++ (cppoptlib L-BFGS) fast
  path, an optional Ceres-Solver backend, and JAX / PyTorch reference
  backends.
- `sfw-reconstruct` CLI for headless TIFF stacks.
- napari plugin "SFW Reconstruction" exposing the same pipeline interactively.
- Pre-built wheels for Linux (x86_64, cppoptlib backend only) and macOS
  (arm64, cppoptlib + Ceres) on Python 3.12 and 3.13.
