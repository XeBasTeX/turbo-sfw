"""Data-driven regularisation (λ) selection for Sliding Frank-Wolfe.

SFW minimises ``½‖Φ(a, x) − y‖² + λ‖a‖₁`` and stops as soon as its dual
certificate satisfies ``max Φ*(y − Φ(a, x)) ≤ λ``. Choosing ``λ`` as a fixed
multiple of pixel noise, even scaled by the PSF norm ``‖h‖₂`` as
``lambda_scale`` is, ignores the frame size, spatially correlated background,
and emitter-dependent shot noise or PSF mismatch.

Three complementary data-motivated estimators are provided via
:func:`estimate_lambda`:

- ``"certificate"`` (default, ~1–2 ms/frame, no solver sweep): calibrates ``λ``
  directly to the null distribution of ``max Φ*(noise)`` at false-alarm rate
  ``alpha`` using the 2-D Gaussian random field Euler-characteristic excursion
  formula (Adler 1981; Worsley 1995) and a pedestal-invariant lower-tail dual
  noise estimator that adapts automatically to spatially correlated background.
- ``"ebic"`` (Extended BIC over a parallel ``λ`` path): solves a log-spaced path
  above the dual-certificate noise floor in one parallel batch call, refits
  unbiased non-negative amplitudes, and minimises Extended BIC (3 continuous
  degrees of freedom ``(a, y, x)`` per atom plus support-search penalty). Adapts
  to high-SNR shot noise and PSF model mismatch.
- ``"cv"`` (heteroscedastic data-fission cross-validation with 1-SE rule):
  estimates local pixel variance from the 2-D discrete Laplacian, splits the
  frame into independent training and validation views ``y ± z`` (Leiner et al.
  2023), and selects the sparsest ``λ`` within one paired standard error of the
  minimum validation MSE.

For large image stacks, :func:`estimate_lambda_scale` calibrates the dimensionless
``lambda_scale`` (``λ / noise_std``, scaled by the PSF width as in
:mod:`sfw.pipeline`) on a small sample of frames so batch reconstruction runs at
full native C++ speed.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from sfw import _lambda
from sfw._backends import Backend
from sfw._lambda import (
    DEFAULT_ALPHA,
    DEFAULT_LAMBDA_SCALE,
    DEFAULT_N_GRID,
    LAMBDA_METHODS,
    LambdaMethod,
    RunnerFactory,
    _forward_frame,  # noqa: F401  (re-exported for tests and examples)
    as_rng,
    check_lambda_args,
    lambda_for,
)
from sfw._model import PsfModel
from sfw._options import SolverOptions
from sfw._validate import as_frame, as_stack, require_int, require_positive
from sfw.background import MIN_NOISE
from sfw.grid import Grid, resolve_grid
from sfw.psf import PSFLike, as_psf
from sfw.solver import DEFAULT_MAX_ITER, Runner

__all__ = [
    "DEFAULT_ALPHA",
    "LAMBDA_METHODS",
    "LambdaMethod",
    "estimate_lambda",
    "estimate_lambda_scale",
]


def _build_psf_model(psf: PSFLike, grid: Grid, nx: int) -> tuple[PsfModel, float]:
    """Return ``(model, sigma_px)``: the NumPy mirror of the C++ ``ForwardModel``."""
    model = as_psf(psf)
    return model.model(grid, nx), model.effective_sigma_px(grid, nx)


def _runner_factory(
    psf: PSFLike, backend: Backend, max_iter: int, options: SolverOptions | None
) -> RunnerFactory:
    def make(grid: Grid) -> Runner:
        return Runner(grid, psf, backend=backend, max_iter=max_iter, options=options)

    return make


def estimate_lambda(
    frame: npt.ArrayLike,
    psf: PSFLike,
    *,
    grid: Grid | None = None,
    method: LambdaMethod = "certificate",
    alpha: float = DEFAULT_ALPHA,
    subtract_background: bool = True,
    noise_std: float | None = None,
    n_grid: int = DEFAULT_N_GRID,
    backend: Backend = "cpp",
    max_iter: int = DEFAULT_MAX_ITER,
    options: SolverOptions | None = None,
    n_threads: int = 0,
    rng: np.random.Generator | int | None = None,
) -> float:
    """Estimate the SFW L1 regularisation weight ``λ`` for a 2-D frame.

    Parameters
    ----------
    frame : (Ny, Nx) array-like
        Input 2-D acquisition (raw with camera pedestal or already
        background-subtracted). Returned ``λ`` is in the units of ``frame``.
    psf : GaussianPSF, KernelPSF or float
        The PSF model. A bare ``float`` is a Gaussian width in ``grid`` units.
    grid : sfw.Grid, optional
        Position domain; defaults to :meth:`Grid.unit`.
    method : ``"certificate"`` (default), ``"ebic"``, ``"cv"`` or ``"auto"``
        - ``"certificate"`` / ``"auto"``: fast dual-certificate extreme-value
          threshold controlling false alarms at rate ``alpha`` (~1–2 ms).
        - ``"ebic"``: Extended BIC over a parallel ``λ`` sweep above the
          certificate noise floor; adapts to shot noise and PSF mismatch.
        - ``"cv"``: heteroscedastic data-fission cross-validation with the 1-SE
          sparsity rule.
    alpha : float
        Target per-frame false-alarm probability in ``(0, 1)`` (default 0.01).
    subtract_background : bool
        Subtract the 2-D deterministic background surface (:attr:`BackgroundEstimate.map`)
        before inspecting ``Φ*(frame)`` (default ``True``). Safe to leave
        ``True`` even on already-subtracted frames.
    noise_std : float, optional
        Known pixel background RMS; estimated via :func:`estimate_background`
        when omitted.
    n_grid : int
        Number of log-spaced candidate ``λ`` values for ``"ebic"`` and ``"cv"``.
    backend, max_iter, options, n_threads
        Solver settings used by ``"ebic"`` and ``"cv"``.
    rng : Generator or int, optional
        Random number generator or seed for ``"cv"`` (default: seeded with 0 for
        deterministic output).

    Returns
    -------
    float
        Strictly positive regularisation ``λ`` in the units of ``frame``.
    """
    check_lambda_args(method, alpha, n_grid)
    if noise_std is not None:
        require_positive("noise_std", noise_std, allow_zero=True)
    arr = as_frame(frame, dtype=np.float64, min_size=2, finite=True)
    grid = resolve_grid(grid, arr.shape[1])

    if subtract_background or noise_std is None:
        sub, bg = _lambda.subtract_background(arr, psf, grid)
        sub = sub if subtract_background else arr
        eff_noise_std = bg.noise_std if noise_std is None else float(noise_std)
    else:
        sub, eff_noise_std = arr, float(noise_std)

    return lambda_for(
        sub,
        eff_noise_std,
        psf=psf,
        grid=grid,
        method=method,
        make_runner=_runner_factory(psf, backend, max_iter, options),
        alpha=alpha,
        n_grid=n_grid,
        n_threads=n_threads,
        rng=rng,
    )


def estimate_lambda_scale(
    frames: np.ndarray | Sequence[np.ndarray],
    psf: PSFLike,
    *,
    grid: Grid | None = None,
    n_frames: int = 10,
    method: LambdaMethod = "ebic",
    alpha: float = DEFAULT_ALPHA,
    n_grid: int = DEFAULT_N_GRID,
    backend: Backend = "cpp",
    max_iter: int = DEFAULT_MAX_ITER,
    options: SolverOptions | None = None,
    n_threads: int = 0,
    rng: np.random.Generator | int | None = None,
) -> float:
    """Estimate ``lambda_scale`` from a sample of stack frames.

    Samples up to ``n_frames`` evenly spaced frames (keeping memory-mapped
    stacks out of core), estimates ``λ`` on each via :func:`estimate_lambda`,
    and returns the median ``lambda_scale`` that gives that ``λ`` (``λ /
    noise_std``, divided by the PSF-width factor of :mod:`sfw.pipeline`), ready
    for :func:`reconstruct_stack` or :func:`prepare_frame`.

    Defaults to ``method="ebic"`` because only ``n_frames`` frames are solved,
    giving shot-noise and PSF-mismatch robustness at negligible cost before a
    fast batch reconstruction of the full stack.
    """
    require_int("n_frames", n_frames, min_value=1)
    check_lambda_args(method, alpha, n_grid)
    seq = as_stack(frames, "frames") if isinstance(frames, np.ndarray) else frames
    if len(seq) == 0:
        raise ValueError("frames contains no frames")

    indices = np.linspace(0, len(seq) - 1, min(int(n_frames), len(seq)), dtype=int)
    resolved: LambdaMethod = "ebic" if method == "auto" else method
    gen = as_rng(rng)
    make_runner = _runner_factory(psf, backend, max_iter, options)

    scales: list[float] = []
    for idx in indices:
        sub, bg = _lambda.subtract_background(seq[int(idx)], psf, grid)
        if float(np.max(np.abs(sub))) <= MIN_NOISE and bg.noise_std <= MIN_NOISE:
            continue  # skip completely blank frames
        lam = lambda_for(
            sub,
            bg.noise_std,
            psf=psf,
            grid=resolve_grid(grid, sub.shape[1]),
            method=resolved,
            make_runner=make_runner,
            alpha=alpha,
            n_grid=n_grid,
            n_threads=n_threads,
            rng=gen,
        )
        unit = _lambda.noise_lambda(1.0, bg.noise_std, psf, grid, sub.shape[1])
        scales.append(lam / unit)

    if not scales:
        return DEFAULT_LAMBDA_SCALE
    return float(np.median(scales))
