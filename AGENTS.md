# Repository guide

## Project overview

OG-SMLM implements Sliding Frank-Wolfe reconstruction for Single Molecule
Localization Microscopy. It recovers discrete molecule positions and
amplitudes from blurry microscopy image stacks using off-the-grid sparse
optimization.

## Setup and verification

The project uses `uv` and requires Python 3.12 or newer.

```bash
uv sync
make format
make lint
make test       # fast suite: no GUI or slow integration tests
make test-all   # complete suite
make build      # rebuild editable C++ extensions
make tidy       # clang-tidy: core C++ backend
make tidy-all   # clang-tidy: core and optional Ceres backends
```

For Python changes, run `make format && make lint`. For C++ changes, run
`make tidy`; also run `make tidy-ceres` when changing the Ceres backend. The
goal is no diagnostics from the applicable commands: fix warnings in
project-owned code rather than accepting or suppressing them. Use `make
tidy-fix` for safe core-backend fixes and `make tidy-fix-all` when the Ceres
backend is in scope. For new scripts or non-trivial code changes, run the
affected code path as well. Use targeted tests during development, for example:

```bash
uv run pytest tests/test_cpp_backends.py::TestTwoSpikes::test_finds_both
```

Quickstart entry points:

```bash
uv run python examples/quickstart.py
uv run sfw-reconstruct stack.tif -o out.npz
```

## Architecture

`src/sfw/` is the canonical src-layout package.

- `src/sfw/_cpp/`: pybind11 SFW solvers: `_cpp_sfw` (cppoptlib) and
  `_cpp_sfw_ceres` (Ceres). Shared C++20 backbone lives in modular `namespace
  sfw` headers (`types.hpp`, `grid.hpp`, `fft.hpp`, `atoms.hpp`,
  `forward_model.hpp`, `objective.hpp`, `sfw.hpp`, `splat.hpp`,
  `pybind_common.hpp`), re-exported via `cpp_sfw_common.hpp`. Each extension
  defines one `SolverBackend` traits struct; `pybind_common.hpp` builds the
  identical Python bindings from it.
- `src/sfw/__init__.py`: the public API, re-exported from the modules below.
- `src/sfw/solver.py`: `create_runner` / `Runner`, `create_amplitude_optimizer`,
  `SolverOptions` (backend-agnostic tuning), and the v0.1 deprecation shims.
- `src/sfw/result.py`: `Reconstruction`, the backend-independent result type.
- `src/sfw/grid.py`: `Grid`, the coordinate system and pixel conversions.
- `src/sfw/_model.py`: NumPy mirror of the C++ forward model (analytic
  Gaussian, cubic B-spline for custom kernels), used by `astro` and the `λ`
  estimators. Keep it in step with `_cpp/forward_model.hpp`.
- `src/sfw/astro.py`: FITS/JWST utilities and pure-NumPy forward models used
  as reconstruction test ground truth.
- `src/sfw/psf.py`, `background.py`, `regularization.py`, and `render.py`: PSF
  models (`GaussianPSF`, `KernelPSF`) and estimation, background estimation,
  data-driven `λ` selection (`estimate_lambda`, `estimate_lambda_scale`), and
  rendering utilities.
- `src/sfw/pipeline.py`: stack reconstruction (background subtraction,
  per-frame regularisation, batching), shared by the CLI and Napari plugin.
- `src/sfw/cli.py`: batch `sfw-reconstruct` CLI.
- `src/sfw/_napari/`: optional Napari plugin.

The reconstruction loop computes a dual certificate, selects a new atom,
optimizes amplitudes, jointly refines positions and amplitudes, and prunes
near-zero atoms. It stops on the signed certificate, on a repeated atom position,
or at the iteration cap, and reports which in `Reconstruction.stop_reason`.

After changing the solver or the pipeline, check accuracy against ground truth
with `uv run python examples/bench_epfl_gt.py`.

## C++ changes

`CMakeLists.txt` is canonical for compile flags. Keep `.clangd` and Makefile
flags aligned when compilation settings change. Use `make tidy` for the
one-shot clang-tidy report.

Keep diagnostics clean in project-owned code. Do not modify vendored or system
headers merely to silence their diagnostics.

## Test categories

`gui` tests require Qt/Napari. `slow` tests cover optional STPSF integration.
Both run under `make test-all`; the fast `make test` target skips them and
disables Napari's autouse pytest plugin.

## C++ tidy targets

`make tidy` checks the always-built cppoptlib backend. `make tidy-ceres` checks
the optional Ceres backend when configured, and `make tidy-all` checks both.
The Ceres pass is separate because parsing its template-heavy dependency graph
is substantially slower; it is required whenever Ceres code changes and before
release validation.
