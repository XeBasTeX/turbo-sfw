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

The fast path is a C++ pybind11 backend (cppoptlib L-BFGS, optional Ceres).
JAX and PyTorch backends are kept for benchmarking and reference.

## Install

```bash
pip install og-smlm                  # C++ backend only (default)
pip install og-smlm[napari]          # + napari plugin
pip install og-smlm[jax]             # + JAX benchmarking backend
pip install og-smlm[torch]           # + PyTorch reference backend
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
--backend cpp        # cpp (default) | ceres | jax | torch
--n-frames 500       # subsample the stack
```

The output `.npz` contains `a` (amplitudes), `x` (positions, shape `(N, 2)`),
and `frame_idx` (per-spike source frame).

### Python

```python
import sfw
from sfw import render

# Per-frame solver, C++ backend (Ny, Nx = frame shape; pass Ny == Nx for square)
run = sfw.create_runner(Ny=256, Nx=256, gauche=0.0, droit=1.0, sigma=0.015, backend="cpp")
result = run(acquisition, regul=1e-3)
# result.a, result.x, result.n_spikes, result.energy, ...

# Render the measure as a super-resolved image:
img = render.gaussian_image(result.a, result.x, N=1024, sigma=0.005)
```

### napari plugin

```bash
napari            # then: Plugins -> SFW Reconstruction
```

The widget takes the active Image layer, runs SFW per frame, and adds two
Image layers with the reconstruction: a per-frame super-resolved stack that
follows the time slider, and a sum projection over all frames (hidden by
default).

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

`examples/` contains the end-to-end real-data drivers used during development:

- `smlm_real_data_jax.py` — JAX backend on the EPFL SMLM challenge stack
- `smlm_real_data_torch.py` — PyTorch backend on the same data

Both expect the `mdpi_smlm/` data directory to be present at the repo root.

## License

MIT.
