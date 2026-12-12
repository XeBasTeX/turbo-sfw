"""Stack reconstruction: the one pipeline shared by the CLI and napari plugin.

Each frame is background-subtracted and solved with a regularisation
proportional to its own noise level (:func:`prepare_frame`). Skipping the
background step makes SFW explain the camera pedestal with atoms: on the EPFL
``MT0.N1.HD`` benchmark that is the difference between a Jaccard index of 0.05
and 0.47 (see ``examples/bench_epfl_gt.py``).

Results are in the units of the input: amplitudes in counts, ``reguls`` the
λ actually applied to each frame. They hold the detections inside the frame
only: atoms the solver placed just outside it, to explain light spilling in
from a source there, are dropped (see :meth:`Reconstruction.in_frame`). Internally the stack is divided by its
maximum for conditioning; that scaling is undone before results are returned,
so a ``regul`` read here can be passed straight to :func:`sfw.create_runner`.

Choosing ``lambda_scale``
-------------------------
:data:`DEFAULT_LAMBDA_SCALE` is the value that maximised the Jaccard index on
that benchmark. It is a starting point rather than a constant of nature: as in
Denoyelle et al. (2019, §5.3.2), the reliable way to set it for a new kind of
data is to maximise a detection score on a few annotated frames. Raise it if
frames report false detections, lower it if dim molecules are missed.
"""

from __future__ import annotations

import warnings
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from sfw.background import estimate_background
from sfw.grid import Grid
from sfw.psf import PSFLike
from sfw.result import Reconstruction
from sfw.solver import (
    DEFAULT_MAX_ITER,
    Backend,
    Runner,
    SolverOptions,
    _legacy_options,
)

__all__ = [
    "DEFAULT_LAMBDA_SCALE",
    "FrameBatch",
    "StackReconstruction",
    "iter_reconstruct_stack",
    "prepare_frame",
    "reconstruct_stack",
]

DEFAULT_LAMBDA_SCALE = 3.0
_DEFAULT_BATCH_SIZE = 32
# A frame with no measurable noise (e.g. a blank frame) still needs a strictly
# positive regularisation for the solver to accept it.
_MIN_NOISE = 1e-12


def prepare_frame(
    frame, lambda_scale: float = DEFAULT_LAMBDA_SCALE
) -> tuple[np.ndarray, float]:
    """Background-subtract one frame and choose its regularisation.

    Returns ``(frame - background, lambda_scale * noise_std)``: exactly what
    :func:`reconstruct_stack` solves, ready for a :class:`sfw.Runner`::

        sub, regul = sfw.prepare_frame(frame)
        rec = run(sub, regul)
    """
    if not lambda_scale > 0.0:
        raise ValueError(f"lambda_scale must be > 0, got {lambda_scale}")
    arr = np.array(frame, dtype=np.float64)
    bg = estimate_background(arr)
    arr -= bg.level
    return arr, lambda_scale * max(bg.noise_std, _MIN_NOISE)


@dataclass(frozen=True)
class FrameBatch:
    """Results for ``frames[start : start + len(results)]``."""

    start: int
    results: list[Reconstruction]
    reguls: np.ndarray


@dataclass(frozen=True, eq=False)
class StackReconstruction:
    """All detections of a stack, concatenated over frames.

    Attributes
    ----------
    a : (M,) amplitudes, in the units of the input stack.
    positions : (M, 2) ``[y, x]`` positions in ``grid`` units.
    frame_idx : (M,) index of the frame each detection comes from.
    reguls : (F,) regularisation applied to each frame, in input units.
    results : per-frame :class:`sfw.Reconstruction`.
    grid, shape : the domain and the ``(Ny, Nx)`` frame shape.
    """

    a: np.ndarray
    positions: np.ndarray
    frame_idx: np.ndarray
    reguls: np.ndarray
    grid: Grid
    shape: tuple[int, int]
    results: list[Reconstruction] = field(repr=False)

    @classmethod
    def from_results(
        cls, results: list[Reconstruction], reguls: np.ndarray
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
            results=list(results),
        )

    @property
    def n_frames(self) -> int:
        return len(self.results)

    @property
    def stop_reasons(self) -> Counter:
        """How many frames ended for each ``Reconstruction.stop_reason``."""
        return Counter(r.stop_reason for r in self.results)

    def to_pixels(self) -> np.ndarray:
        """``(M, 2)`` ``[row, col]`` positions in source-pixel coordinates."""
        return self.grid.to_pixels(self.positions, self.shape)

    @property
    def x(self) -> np.ndarray:
        """Deprecated alias of :attr:`positions`."""
        warnings.warn(
            "StackReconstruction.x is deprecated; use .positions.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.positions


def _as_stack(stack) -> np.ndarray:
    if not isinstance(stack, np.ndarray):
        stack = np.asarray(stack)
    if stack.ndim == 2:
        stack = stack[None]
    if stack.ndim != 3:
        raise ValueError(f"Expected a 2D or 3D stack, got shape {stack.shape}")
    if len(stack) == 0:
        raise ValueError("stack contains no frames")
    return stack


def iter_reconstruct_stack(
    stack,
    psf: PSFLike,
    *,
    grid: Grid | None = None,
    lambda_scale: float | None = None,
    regul: float | None = None,
    max_iter: int = DEFAULT_MAX_ITER,
    backend: Backend = "cpp",
    options: SolverOptions | None = None,
    n_threads: int = 0,
    batch_size: int = _DEFAULT_BATCH_SIZE,
    scale: float | None = None,
    **legacy_kwargs: Any,
) -> Iterator[FrameBatch]:
    """Reconstruct a stack lazily, yielding one :class:`FrameBatch` at a time.

    Frames are materialised one batch at a time, so a memory-mapped stack stays
    out of core, and a caller can report progress or stop between batches.

    Parameters
    ----------
    stack : ``(F, Ny, Nx)`` or ``(Ny, Nx)`` array. Ny and Nx must be even.
    psf : GaussianPSF, KernelPSF, or a Gaussian width in ``grid`` units.
    grid : domain of the positions; defaults to :meth:`Grid.unit`.
    lambda_scale : regularisation as a multiple of each frame's noise level
        (default :data:`DEFAULT_LAMBDA_SCALE`).
    regul : a fixed regularisation for every frame, in input units, instead of
        ``lambda_scale``.
    max_iter : cap on SFW iterations (and atoms) per frame.
    backend, options : see :func:`sfw.create_runner`.
    n_threads : worker threads per batch (0 = every core).
    batch_size : frames materialised per batch.
    scale : the stack maximum, if already known: skips a full pass over an
        out-of-core stack. Only used for conditioning.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")
    if regul is not None and lambda_scale is not None:
        raise ValueError("pass either regul or lambda_scale, not both")
    if regul is not None and not (np.isfinite(regul) and regul > 0.0):
        raise ValueError(f"regul must be finite and > 0, got {regul}")
    if lambda_scale is None:
        lambda_scale = DEFAULT_LAMBDA_SCALE
    if not lambda_scale > 0.0:
        raise ValueError(f"lambda_scale must be > 0, got {lambda_scale}")
    stack = _as_stack(stack)
    grid = Grid.unit(stack.shape[2]) if grid is None else grid
    options, legacy_max = _legacy_options(
        "iter_reconstruct_stack", legacy_kwargs, grid, options
    )
    if legacy_max is not None:
        max_iter = legacy_max
    runner = Runner(grid, psf, backend=backend, max_iter=max_iter, options=options)

    if scale is None:
        scale = float(np.max(stack))
    elif not np.isfinite(scale):
        raise ValueError(f"scale must be finite, got {scale}")
    scale = max(float(scale), 1e-12)

    for start in range(0, len(stack), batch_size):
        frames = np.array(stack[start : start + batch_size], dtype=np.float64) / scale
        reguls = np.empty(len(frames), dtype=np.float64)
        for i, frame in enumerate(frames):
            frames[i], reguls[i] = prepare_frame(frame, lambda_scale)
        if regul is not None:
            reguls[:] = regul / scale
        results = runner.run_batch(frames, reguls, n_threads=n_threads)
        yield FrameBatch(
            start=start,
            results=[r.cropped().scaled(scale) for r in results],
            reguls=reguls * scale,
        )


def reconstruct_stack(stack, psf: PSFLike, **kwargs: Any) -> StackReconstruction:
    """Reconstruct a stack; see :func:`iter_reconstruct_stack` for the options."""
    results: list[Reconstruction] = []
    reguls: list[np.ndarray] = []
    for batch in iter_reconstruct_stack(stack, psf, **kwargs):
        results.extend(batch.results)
        reguls.append(batch.reguls)
    return StackReconstruction.from_results(results, np.concatenate(reguls))
