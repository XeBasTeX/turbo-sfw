"""Type stubs for the cppoptlib backend extension (built from _cpp/cpp_sfw.cpp).

Private: use sfw.create_runner. Backend options (``**options``):
``line_search`` ("MORE_THUENTE" | "HAGER_ZHANG"); ``lbfgs_memory`` must be 10.
"""

from typing import Any

import numpy as np

class SFWResult:
    """Raw backend result; the public API wraps it in sfw.Reconstruction."""

    a: list[float]
    x: list[float]  # flattened (n_spikes * 2,) [y0, x0, y1, x1, ...]
    n_spikes: int
    energy: list[float]
    max_eta: float
    runtime: float
    stop_reason: str  # "certificate", "stalled" or "max_iter"

fft_backend: str
default_tol: float
supports_float32: bool
fixed_lbfgs_memory: int  # 0 when configurable
line_searches: tuple[str, ...]

def run_sfw(
    acquis: Any,
    regul: float,
    n_iter: int = 10,
    gauche: float = 0.0,
    droit: float = 1.0,
    sigma: float = 0.02,
    lbfgs_maxiter: int = 200,
    tol: float = ...,
    merge_dist: float = -1.0,
    dtype: str = "float64",
    psf: Any = None,
    **options: Any,
) -> SFWResult: ...
def run_sfw_batch(
    batch: Any,
    reguls: Any,
    n_iter: int = 10,
    gauche: float = 0.0,
    droit: float = 1.0,
    sigma: float = 0.02,
    lbfgs_maxiter: int = 200,
    tol: float = ...,
    merge_dist: float = -1.0,
    n_threads: int = 0,
    psf: Any = None,
    **options: Any,
) -> list[SFWResult]: ...
def optimize_amplitudes(
    acquis: Any,
    x: Any,
    regul: float,
    a0: Any = None,
    gauche: float = 0.0,
    droit: float = 1.0,
    sigma: float = 0.02,
    lbfgs_maxiter: int = 200,
    dtype: str = "float64",
    nonneg: bool = False,
    psf: Any = None,
    **options: Any,
) -> tuple[np.ndarray, float]: ...
def render_splat(
    a: Any,
    x: Any,
    offsets: Any,
    N_out_y: int,
    N_out_x: int,
    gauche: float = 0.0,
    droit: float = 1.0,
    sigma: float = 0.005,
    n_threads: int = 0,
    radius_sigmas: float = 4.0,
) -> np.ndarray: ...
def render(
    a: Any,
    x: Any,
    N_out_y: int,
    N_out_x: int,
    gauche: float = 0.0,
    droit: float = 1.0,
    sigma: float = 0.005,
    dtype: str = "float64",
) -> np.ndarray: ...
