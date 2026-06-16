# OG-SMLM — Sliding Frank-Wolfe for SMLM

Off-the-grid sparse reconstruction for Single Molecule Localization Microscopy
(SMLM). The [Sliding Frank-Wolfe (SFW)](https://hal.science/hal-02361722)
algorithm recovers discrete Radon measures — positions and amplitudes of
fluorescent molecules — directly from blurry image stacks, without committing
to a pixel grid.

The fast path is a C++ pybind11 backend (cppoptlib L-BFGS). An optional
[Ceres Solver](http://ceres-solver.org) backend is also available.
JAX and PyTorch backends exist for benchmarking and reference.

## Install

### macOS (Apple Silicon) — recommended

Pre-built wheels include both the `cpp` and `ceres` backends:

```bash
pip install og-smlm
```

No additional system libraries required.

### Linux (x86_64)

Pre-built wheels include the `cpp` backend only (Ceres requires a from-source
build, see below):

```bash
pip install og-smlm
```

### Optional extras

```bash
pip install og-smlm[jax]    # JAX benchmarking backend (CPU or GPU)
pip install og-smlm[torch]  # PyTorch reference backend
pip install og-smlm[all]    # everything
```

### Building from source

You need a C++20 compiler (GCC 12+, Clang 14+, Apple Clang 15+) and Eigen.
FFTW (accelerates the forward operator) and Ceres Solver (enables
`backend="ceres"`) are optional but recommended:

```bash
# macOS:
brew install eigen ceres-solver fftw

# Debian/Ubuntu:
sudo apt install libeigen3-dev libceres-dev libfftw3-dev

pip install og-smlm
```

Eigen is auto-fetched via CMake if not found on the system.

## Quick start

### Python

```python
import numpy as np
import sfw
from sfw import render

# Load your frame: a 2D float64 array, background-subtracted.
# Values should be in [0, 1] or a consistent intensity scale.
frame = ...  # shape (Ny, Nx)

# Build a per-frame solver.
# gauche/droit are the physical bounds of the domain (typically 0.0/1.0).
# sigma is the PSF standard deviation in the same normalized units.
run = sfw.create_runner(
    Ny=256, Nx=256,
    gauche=0.0, droit=1.0,
    sigma=0.015,        # ~1.5 % of the field width; auto-estimate with estimate_psf_sigma()
    backend="cpp",      # "cpp" (default) | "ceres" | "jax" | "torch"
)

# Run reconstruction on one frame.
# regul is the regularization parameter λ — larger = fewer, sparser detections.
result = run(frame, regul=1e-3)

# result fields:
#   n_spikes  — number of detected molecules
#   a         — list[float], amplitudes (length n_spikes)
#   x         — list[float], flattened positions, row-major (length n_spikes * 2)
#   max_eta   — dual certificate value; < 1.0 means the algorithm converged cleanly
#   runtime   — wall time in seconds

positions = np.array(result.x).reshape(result.n_spikes, 2)  # shape (n_spikes, 2)
amplitudes = np.array(result.a)                              # shape (n_spikes,)

# Render as a super-resolved image (dense Gaussian splatting).
# N is the output image side (pixels); sigma is the rendering PSF width.
img = render.gaussian_image(amplitudes, positions, N=1024, sigma=0.005)
```

### PSF estimation

If you don't know sigma, estimate it from the data:

```python
from sfw import estimate_psf_sigma, check_sigma

# estimate_psf_sigma takes a list of frames and returns sigma in pixels.
# Divide by the number of pixels per side to convert to normalized [0, 1] units.
sigma_px = estimate_psf_sigma(frames_list, n_frames=20)  # e.g. 2.1 px
sigma = sigma_px / Nx                                    # normalized

check_sigma(sigma, Nx)  # prints assumed / physical sigma for a sanity check
```

### Background estimation

The algorithm expects a background-subtracted frame. Use the built-in estimator:

```python
from sfw import estimate_background

bg = estimate_background(frame_raw)
frame = frame_raw - bg.level        # background-subtracted
regul = 1e-4 * bg.noise_std        # scale λ to per-frame noise
```

### Multi-frame stack

```python
import tifffile
import sfw
from sfw import estimate_background, render
import numpy as np

stack = tifffile.imread("stack.tif").astype(np.float64)
stack /= stack.max()

run = sfw.create_runner(Ny=stack.shape[1], Nx=stack.shape[2],
                        gauche=0.0, droit=1.0, sigma=0.015)

all_a, all_x = [], []
for frame in stack:
    bg = estimate_background(frame)
    result = run(frame - bg.level, regul=1e-4 * bg.noise_std)
    all_a.append(np.array(result.a))
    all_x.append(np.array(result.x).reshape(result.n_spikes, 2))

all_a = np.concatenate(all_a)
all_x = np.concatenate(all_x)
img = render.gaussian_image(all_a, all_x, N=2048, sigma=0.005)
```

### Choosing a backend

| Backend | When to use |
|---------|-------------|
| `"cpp"` | Default. Fast C++ L-BFGS via cppoptlib. Always available. |
| `"ceres"` | Ceres Solver L-BFGS. Slightly more robust on ill-conditioned frames; macOS wheels include it, Linux requires a from-source build. |
| `"jax"` | JAX static SFW, GPU-capable. Compile-once / run-many pattern; best for large stacks. Requires `pip install og-smlm[jax]`. |
| `"torch"` | PyTorch reference backend (square frames only). Requires `pip install og-smlm[torch]`. |

### CLI

```bash
sfw-reconstruct path/to/stack.tif --output reconstruction.npz
```

Key flags:
```
--sigma 0.015        # PSF sigma in [0, 1] units; auto-estimated if omitted
--lambda-scale 1e-4  # regularisation = scale × per-frame noise std
--max-spikes 160     # max Diracs per frame
--backend cpp        # cpp (default) | ceres | jax | torch
--n-frames 500       # process only the first N frames
```

The output `.npz` contains `a` (amplitudes), `x` (positions, shape `(N, 2)`),
and `frame_idx` (source frame index per spike).

## End-to-end example

`main.py` at the repo root reconstructs a single frame from the
[EPFL SMLM benchmark](https://srm.epfl.ch/DatasetDetails?id=14) stack and
saves a side-by-side PNG of the acquisition and the super-resolved render:

```bash
pip install og-smlm matplotlib   # matplotlib is not in the base install

# Download the experimental stack from https://srm.epfl.ch/DatasetDetails?id=14
# and place it at mdpi_smlm/real_data_smlm.tif, then:
python main.py
```

`examples/` contains the full multi-frame drivers (JAX and PyTorch backends,
checkpoint logic, parallel processing) used for the benchmark experiments.

## Development

```bash
uv sync --extra all --extra dev
make build       # editable install via scikit-build-core → CMake
make test
make format && make lint
```

## License

MIT.
