# Changelog

All notable changes to this project will be documented in this file. The
format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
the project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

Reconstructions change in this release, so re-run stacks instead of comparing
them with earlier output. On the EPFL `MT0.N1.HD` dataset (500 held-out frames,
Jaccard index at 100 nm) the CLI and napari pipeline went from 0.05 to 0.47,
with about 14 iterations per frame instead of 160.

### Python API

The public API is built around a few typed objects. The v0.1 call forms still
work and emit a `DeprecationWarning`; a later release will remove them.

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
- `reconstruct_stack(..., regul=...)` fixes λ instead of scaling it to the
  noise, and `sfw.prepare_frame(frame)` exposes the pipeline's per-frame
  preprocessing.
- `Grid.to_pixels`, `Grid.from_pixels` and `Grid.sigma_to_px` convert between
  grid units and pixels for any frame shape.
- `sfw.render.splat(result, sigma_px=..., upsample=...)` renders any result
  type; `render.upsampled_pixel_size` gives its pixel size in source pixels.
- `check_sigma(psf, frames, *, rtol)` returns a `SigmaCheck` and warns instead
  of printing. `estimate_psf_sigma` accepts a frame, a stack or a list.
- `sfw.astro` is imported on first use, and `fit_gaussian_sigma` moved to
  `sfw.psf` (still importable from `sfw.astro`).
- CLI: `--sigma-px` (pixels) next to `--sigma` (grid units), `--max-iter`, and
  a `pixels` array in the output.
- napari widget: the PSF width is set in pixels and the cap is `max_iter`. A
  `ReconstructWidget` class holds the run state, which used to be module-level
  globals shared by every widget.

Deprecated: `create_runner(Ny, Nx, gauche, droit, sigma)`, the `max_spikes=`
keyword (use `max_iter=`), loose solver keywords such as `lbfgs_maxiter=` (use
`options=SolverOptions(...)`), `Reconstruction.x` and `StackReconstruction.x`
(use `positions`), `astro.sigma_px_to_norm`, and the CLI's `--max-spikes`.

The native extensions' `nIter` keyword is now `n_iter`, they reject unknown
keywords, and `render_splat_batch` is replaced by `render_splat`. The
extensions are private, so this only affects code that imported them directly.

### Changed

- The CLI and napari plugin now subtract each frame's background. They used to
  solve raw frames, so atoms were spent on the camera's offset.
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

- Edge bias. The forward model convolved circularly, so a PSF tail wrapped
  across the frame and pulled sources near an edge inward: by half a pixel at
  1 px from the edge (sigma = 1.5 px), and by a full pixel on the last column.
  The convolution is now linear: the frame sits in a zero border and the misfit
  is measured on the frame only. The median error at the edge is now below
  0.07 px. Up to 0.35 px remains for a spot cut by the edge, from the bilinear
  interpolation between pixels.
- Atoms may now sit up to 2 PSF sigmas outside the frame, to explain light that
  a source just outside spills in. `Reconstruction.in_frame()` marks the ones
  on the frame's pixels, and `reconstruct_stack`, and so the CLI and napari,
  keep only those. Sources centred outside the frame are still often placed on
  the last column, where the joint step stalls.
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
