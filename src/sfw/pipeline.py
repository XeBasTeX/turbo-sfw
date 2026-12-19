"""Stack reconstruction: the one pipeline shared by the CLI and napari plugin.

Each frame is background-subtracted and solved with a regularisation
proportional to its own noise level (:func:`prepare_frame`). Skipping the
background step makes SFW explain the camera pedestal with atoms: on the EPFL
``MT0.N1.HD`` benchmark that is the difference between a Jaccard index of 0.05
and 0.47 (see ``examples/bench_epfl_gt.py``).

Results are in the units of the input: amplitudes in counts, ``reguls`` the
λ actually applied to each frame. They hold the detections inside the frame
only: atoms the solver placed just outside it, to explain light spilling in
from a source there, are dropped (see :meth:`Reconstruction.in_frame`).
Internally the stack is divided by its maximum for conditioning; that scaling
is undone before results are returned, so a ``regul`` read here can be passed
straight to a :class:`sfw.Runner` call on the same background-subtracted frame
(see :func:`prepare_frame`).

Choosing ``lambda_scale`` / automatic ``λ``
-------------------------------------------
Pass ``lambda_scale="auto"`` (or ``"certificate"``, ``"ebic"``, ``"cv"``) to
calibrate ``lambda_scale`` on a sample of frames via
:func:`sfw.estimate_lambda_scale`, or pass ``regul="auto"`` (or a method name)
to run :func:`sfw.estimate_lambda` per frame. When neither is requested,
:data:`DEFAULT_LAMBDA_SCALE` is used: the value that maximised the Jaccard
index on ``MT0.N1.HD``.

``λ = lambda_scale · noise_std · ‖h‖₂ / ‖h_ref‖₂``, where ``h`` is the
unit-sum PSF stamp and ``h_ref`` a 1.5 px Gaussian. Pixel noise reaches the
certificate as ``noise_std · ‖h‖₂``, and ``‖h‖₂`` falls as ``1 / σ_px``, so
this keeps the false-alarm level of a given ``lambda_scale`` the same at every
PSF width. At 1.5 px the factor is 1 and ``lambda_scale`` is ``λ /
noise_std``.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from sfw._backends import Backend
from sfw._lambda import (
    DEFAULT_ALPHA,
    DEFAULT_LAMBDA_SCALE,
    LAMBDA_METHODS,
    LambdaMethod,
    noise_lambda,
    subtract_and_estimate,
    subtract_background,
)
from sfw._options import SolverOptions
from sfw._validate import as_stack, require_positive
from sfw.grid import Grid
from sfw.psf import PSFLike
from sfw.regularization import estimate_lambda_scale
from sfw.result import Reconstruction
from sfw.solver import DEFAULT_MAX_ITER, Runner

__all__ = [
    "DEFAULT_LAMBDA_SCALE",
    "FrameBatch",
    "StackReconstruction",
    "iter_reconstruct_stack",
    "prepare_frame",
    "reconstruct_stack",
]

_DEFAULT_BATCH_SIZE = 32
_N_CALIBRATION_FRAMES = 10

FramePreparer = Callable[[np.ndarray], tuple[np.ndarray, float]]
"""Maps a raw frame to ``(frame to solve, λ)``."""


def prepare_frame(
    frame: npt.ArrayLike,
    lambda_scale: float | None = None,
    *,
    regul: float | LambdaMethod | None = None,
    psf: PSFLike | None = None,
    grid: Grid | None = None,
    alpha: float = DEFAULT_ALPHA,
) -> tuple[np.ndarray, float]:
    """Remove the 2-D deterministic background from one frame and choose ``λ``.

    Returns ``(frame - bg.map, λ)``: the frame to pass to a :class:`sfw.Runner`
    and the regularisation to solve it with, as :func:`reconstruct_stack` does
    for every frame. The smooth background surface ``bg.map`` (not only a
    scalar offset) is subtracted, so gradients and autofluorescence halos are
    not fitted with atoms. ``λ`` is chosen as in :func:`reconstruct_stack`:

    - ``lambda_scale`` (default :data:`DEFAULT_LAMBDA_SCALE`): ``λ`` is that
      multiple of the frame's residual noise level, scaled by the PSF's
      ``‖h‖₂`` relative to a 1.5 px Gaussian (see "Choosing ``lambda_scale``"
      in :mod:`sfw.pipeline`; without ``psf`` no scaling is applied);
    - ``regul="auto"``, ``"certificate"``, ``"ebic"`` or ``"cv"``: ``λ`` is
      estimated on the frame with :func:`sfw.estimate_lambda` (needs ``psf``);
    - ``regul=<float>``: that fixed ``λ``, in the units of ``frame``.

    Pass the PSF so the background scale matches it; without one a width of
    1.5 px is assumed::

        psf = sfw.GaussianPSF(1.5)
        sub, lam = sfw.prepare_frame(frame, regul="auto", psf=psf)
        rec = sfw.create_runner(sfw.Grid.unit(frame.shape[1]), psf)(sub, lam)
    """
    if isinstance(lambda_scale, str):
        raise TypeError(
            f"lambda_scale must be a number; to estimate λ on the frame use "
            f"prepare_frame(frame, regul={lambda_scale!r}, psf=psf)"
        )
    _check_lambda_choice(regul, lambda_scale)
    if isinstance(regul, str):
        if psf is None:
            raise ValueError(f"psf is required when regul={regul!r}")
        return subtract_and_estimate(
            frame,
            psf,
            grid,
            regul,
            alpha=alpha,
            make_runner=_default_runner(psf),
        )
    sub, bg = subtract_background(frame, psf, grid)
    if regul is not None:
        return sub, float(regul)
    factor = DEFAULT_LAMBDA_SCALE if lambda_scale is None else float(lambda_scale)
    return sub, noise_lambda(factor, bg.noise_std, psf, grid, sub.shape[1])


def _default_runner(psf: PSFLike) -> Callable[[Grid], Runner]:
    return lambda grid: Runner(grid, psf)


@dataclass(frozen=True)
class FrameBatch:
    """Results for ``frames[start : start + len(results)]``."""

    start: int
    results: tuple[Reconstruction, ...]
    reguls: np.ndarray


@dataclass(frozen=True, eq=False)
class StackReconstruction:
    """All detections of a stack, concatenated over frames.

    Attributes
    ----------
    a : (M,) ndarray
        Amplitudes, in the units of the input stack.
    positions : (M, 2) ndarray
        ``[y, x]`` positions in ``grid`` units.
    frame_idx : (M,) ndarray
        Index of the frame each detection comes from.
    reguls : (F,) ndarray
        Regularisation applied to each frame, in input units.
    grid : Grid
        Domain of the positions.
    shape : (Ny, Nx)
        Frame shape.
    results : tuple of Reconstruction
        Per-frame results.
    """

    a: np.ndarray
    positions: np.ndarray
    frame_idx: np.ndarray
    reguls: np.ndarray
    grid: Grid
    shape: tuple[int, int]
    results: tuple[Reconstruction, ...] = field(repr=False)

    @classmethod
    def from_results(
        cls, results: Sequence[Reconstruction], reguls: npt.ArrayLike
    ) -> StackReconstruction:
        """Concatenate per-frame results (all on the same grid and shape)."""
        if not results:
            raise ValueError("results is empty")
        first = results[0]
        return cls(
            a=np.concatenate([r.a for r in results]),
            positions=np.concatenate([r.positions for r in results]),
            frame_idx=np.repeat(
                np.arange(len(results), dtype=np.int32), [r.n_spikes for r in results]
            ),
            reguls=np.asarray(reguls, dtype=np.float64),
            grid=first.grid,
            shape=first.shape,
            results=tuple(results),
        )

    @property
    def n_frames(self) -> int:
        """Number of frames reconstructed, ``F``."""
        return len(self.results)

    @property
    def stop_reasons(self) -> Counter[str]:
        """How many frames ended for each ``Reconstruction.stop_reason``."""
        return Counter(r.stop_reason for r in self.results)

    def to_pixels(self) -> np.ndarray:
        """``(M, 2)`` ``[row, col]`` positions in source-pixel coordinates."""
        return self.grid.to_pixels(self.positions, self.shape)


def _check_lambda_choice(
    regul: float | LambdaMethod | None, lambda_scale: float | LambdaMethod | None
) -> None:
    """Validate the mutually exclusive ``regul`` / ``lambda_scale`` arguments."""
    if regul is not None and lambda_scale is not None:
        raise ValueError("pass either regul or lambda_scale, not both")
    for name, value in (("regul", regul), ("lambda_scale", lambda_scale)):
        if isinstance(value, str):
            if value not in LAMBDA_METHODS:
                raise ValueError(
                    f"{name} method must be one of {LAMBDA_METHODS}, got {value!r}"
                )
        elif value is not None:
            require_positive(name, value)


def _frame_preparer(
    runner: Runner,
    stack: np.ndarray,
    scale: float,
    *,
    regul: float | LambdaMethod | None,
    lambda_scale: float | LambdaMethod | None,
    n_threads: int,
) -> FramePreparer:
    """How each ``stack / scale`` frame is background-subtracted and given λ."""
    psf, grid = runner.psf, runner.grid

    if isinstance(regul, str):
        method: LambdaMethod = regul

        def per_frame_lambda(frame: np.ndarray) -> tuple[np.ndarray, float]:
            return subtract_and_estimate(
                frame,
                psf,
                grid,
                method,
                make_runner=lambda _grid: runner,
                n_threads=n_threads,
            )

        return per_frame_lambda

    if regul is not None:
        fixed = float(regul) / scale

        def fixed_lambda(frame: np.ndarray) -> tuple[np.ndarray, float]:
            return subtract_background(frame, psf, grid)[0], fixed

        return fixed_lambda

    if isinstance(lambda_scale, str):
        lambda_scale = _calibrate_lambda_scale(
            runner, stack, scale, lambda_scale, n_threads
        )
    factor = DEFAULT_LAMBDA_SCALE if lambda_scale is None else float(lambda_scale)

    def noise_scaled_lambda(frame: np.ndarray) -> tuple[np.ndarray, float]:
        return prepare_frame(frame, factor, psf=psf, grid=grid)

    return noise_scaled_lambda


def _calibrate_lambda_scale(
    runner: Runner,
    stack: np.ndarray,
    scale: float,
    method: LambdaMethod,
    n_threads: int,
) -> float:
    """``lambda_scale`` estimated on frames sampled evenly through the stack."""
    n = len(stack)
    idx = np.linspace(0, n - 1, min(_N_CALIBRATION_FRAMES, n), dtype=int)
    sampled = [np.asarray(stack[int(i)], dtype=np.float64) / scale for i in idx]
    return estimate_lambda_scale(
        sampled,
        runner.psf,
        grid=runner.grid,
        method=method,
        backend=runner.backend,
        max_iter=runner.max_iter,
        options=runner.options,
        n_threads=n_threads,
    )


def _stack_scale(stack: np.ndarray, scale: float | None) -> float:
    """The conditioning divisor: the stack maximum, floored away from 0."""
    if scale is None:
        scale = float(np.max(stack))
    elif not np.isfinite(scale):
        raise ValueError(f"scale must be finite, got {scale}")
    return max(float(scale), 1e-12)


def iter_reconstruct_stack(
    stack: npt.ArrayLike,
    psf: PSFLike,
    *,
    grid: Grid | None = None,
    lambda_scale: float | LambdaMethod | None = None,
    regul: float | LambdaMethod | None = None,
    max_iter: int = DEFAULT_MAX_ITER,
    backend: Backend = "cpp",
    options: SolverOptions | None = None,
    n_threads: int = 0,
    batch_size: int = _DEFAULT_BATCH_SIZE,
    scale: float | None = None,
) -> Iterator[FrameBatch]:
    """Reconstruct a stack lazily, yielding one :class:`FrameBatch` at a time.

    Frames are materialised one batch at a time, so a memory-mapped stack stays
    out of core, and a caller can report progress or stop between batches.

    Parameters
    ----------
    stack : (F, Ny, Nx) or (Ny, Nx) array
        Ny and Nx must be even.
    psf : GaussianPSF, KernelPSF or float
        The PSF; a float is a Gaussian width in ``grid`` units.
    grid : Grid, optional
        Domain of the positions; defaults to :meth:`Grid.unit`.
    lambda_scale : float or str, optional
        Regularisation as a multiple of each frame's noise level, scaled by
        the PSF width as described above (default
        :data:`DEFAULT_LAMBDA_SCALE`), or ``"auto"`` / ``"certificate"`` /
        ``"ebic"`` / ``"cv"`` to calibrate the scale from a sample of frames via
        :func:`sfw.estimate_lambda_scale`.
    regul : float or str, optional
        A fixed regularisation for every frame (in input units), or ``"auto"`` /
        ``"certificate"`` / ``"ebic"`` / ``"cv"`` to estimate λ independently on
        every frame via :func:`sfw.estimate_lambda`, instead of ``lambda_scale``.
    max_iter : int
        Cap on SFW iterations (and atoms) per frame.
    backend, options
        See :func:`sfw.create_runner`.
    n_threads : int
        Worker threads per batch (0 = every core).
    batch_size : int
        Frames materialised per batch.
    scale : float, optional
        The stack maximum, if already known: skips a full pass over an
        out-of-core stack. Only used for conditioning.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")
    _check_lambda_choice(regul, lambda_scale)
    stack = as_stack(stack)
    grid = Grid.unit(stack.shape[2]) if grid is None else grid
    runner = Runner(grid, psf, backend=backend, max_iter=max_iter, options=options)
    scale = _stack_scale(stack, scale)
    prepare = _frame_preparer(
        runner,
        stack,
        scale,
        regul=regul,
        lambda_scale=lambda_scale,
        n_threads=n_threads,
    )

    for start in range(0, len(stack), batch_size):
        frames = np.array(stack[start : start + batch_size], dtype=np.float64) / scale
        reguls = np.empty(len(frames), dtype=np.float64)
        for i in range(len(frames)):
            frames[i], reguls[i] = prepare(frames[i])
        results = runner.run_batch(frames, reguls, n_threads=n_threads)
        yield FrameBatch(
            start=start,
            results=tuple(r.cropped().scaled(scale) for r in results),
            reguls=reguls * scale,
        )


def reconstruct_stack(
    stack: npt.ArrayLike,
    psf: PSFLike,
    *,
    grid: Grid | None = None,
    lambda_scale: float | LambdaMethod | None = None,
    regul: float | LambdaMethod | None = None,
    max_iter: int = DEFAULT_MAX_ITER,
    backend: Backend = "cpp",
    options: SolverOptions | None = None,
    n_threads: int = 0,
    batch_size: int = _DEFAULT_BATCH_SIZE,
    scale: float | None = None,
) -> StackReconstruction:
    """Reconstruct a stack; see :func:`iter_reconstruct_stack` for the options."""
    batches = list(
        iter_reconstruct_stack(
            stack,
            psf,
            grid=grid,
            lambda_scale=lambda_scale,
            regul=regul,
            max_iter=max_iter,
            backend=backend,
            options=options,
            n_threads=n_threads,
            batch_size=batch_size,
            scale=scale,
        )
    )
    return StackReconstruction.from_results(
        [r for b in batches for r in b.results],
        np.concatenate([b.reguls for b in batches]),
    )
