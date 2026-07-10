# Changelog

All notable changes to this project will be documented in this file. The
format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
the project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `sfw.create_amplitude_optimizer(...)` — standalone amplitude-only convex
  solve (the SFW convex step) for a caller-supplied set of fixed positions,
  minimising `½‖Φ(a, x) − y‖² + λ‖a‖₁` over the amplitudes. Backed by a new
  `optimize_amplitudes` in both C++ backends (cppoptlib + Ceres); returns
  `(a, loss)`, accepts an optional `a0` warm start and a `nonneg` flag.
- `LICENSE` file (MIT) and `CHANGELOG.md`.
- `py.typed` marker so downstream type-checkers pick up the bundled `.pyi`
  stubs for `_cpp_sfw` and `_cpp_sfw_ceres`.
- PyPI publish job in the wheel-release workflow (Trusted Publishing).

### Changed
- `pyproject.toml`: migrate to PEP 639 SPDX license (`"MIT"` + `license-files`);
  version is now derived from the git tag via `setuptools-scm`; author email
  populated; `Repository` and `Changelog` URLs added.
- README: fix `create_runner` example (uses `Ny, Nx` not `N_ech`); correct the
  required C++ standard to C++20; document that Linux wheels ship without the
  Ceres backend.
- napari widget: per-widget run state lives in a `WidgetState` namespace
  attached via `WeakKeyDictionary` instead of three module-level globals.
- CI: documented why the cibuildwheel test stage is skipped (covered by
  `ci.yml`).
- napari backend dropdown disables the Ceres row by data value rather than by
  display text, so a relabeled row cannot silently fall through to `cpp`.

## [0.1.0] — 2026-06-08

Initial release.

- Sliding Frank-Wolfe SMLM reconstruction with a C++ (cppoptlib L-BFGS) fast
  path, an optional Ceres-Solver backend, and JAX / PyTorch reference
  backends.
- `sfw-reconstruct` CLI for headless TIFF stacks.
- napari plugin "SFW Reconstruction" exposing the same pipeline interactively.
- Pre-built wheels for Linux (x86_64, cppoptlib backend only) and macOS
  (arm64, cppoptlib + Ceres) on Python 3.12 and 3.13.
