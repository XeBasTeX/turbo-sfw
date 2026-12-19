"""Solver entry points: per-frame SFW and the amplitude-only convex step.

::

    grid = sfw.Grid.unit(Nx)
    run = sfw.create_runner(grid, sfw.GaussianPSF(sigma_px=1.5))
    rec = run(frame, regul=1e-3)          # -> sfw.Reconstruction
    rec.positions, rec.a, rec.to_pixels()

Both backends (``"cpp"``: cppoptlib L-BFGS; ``"ceres"``: Ceres L-BFGS) take the
same :class:`SolverOptions`; options that only one backend honours are
rejected by the other rather than silently ignored.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, cast

import numpy as np
import numpy.typing as npt

from sfw._backends import Backend, load_backend
from sfw._lambda import LambdaMethod, subtract_and_estimate
from sfw._options import SolverOptions
from sfw._validate import as_frame, require_int
from sfw.grid import Grid
from sfw.psf import PSFLike, as_psf
from sfw.result import Reconstruction

__all__ = [
    "AmplitudeOptimizer",
    "Backend",
    "Runner",
    "SolverOptions",
    "create_amplitude_optimizer",
    "create_runner",
]

DEFAULT_MAX_ITER = 160


class Runner:
    """Per-frame SFW solver bound to a grid, a PSF and a backend.

    Build it with :func:`create_runner`. Calling it solves one frame; the PSF
    width in grid units is resolved from each frame's width, so one runner
    serves frames of any (even) shape. The grid's pitch is fixed, though: with
    ``Grid.unit(64)``, a 128-wide frame has columns spanning ``[0, 127/63]``,
    not ``[0, 1]``.
    """

    def __init__(
        self,
        grid: Grid,
        psf: PSFLike,
        *,
        backend: Backend = "cpp",
        max_iter: int = DEFAULT_MAX_ITER,
        options: SolverOptions | None = None,
    ) -> None:
        if not isinstance(grid, Grid):
            raise TypeError(f"grid must be a sfw.Grid, got {type(grid).__name__}")
        self.grid = grid
        self.psf = psf
        self.backend = backend
        self.max_iter = require_int("max_iter", max_iter, min_value=0)
        self.options = SolverOptions() if options is None else options
        self._ext = load_backend(backend)
        self._psf = as_psf(psf)  # fail now, not on the first frame
        self.options._backend_kwargs(backend, grid, batch=False)

    def __repr__(self) -> str:
        return (
            f"Runner(grid={self.grid!r}, psf={self.psf!r}, backend={self.backend!r}, "
            f"max_iter={self.max_iter})"
        )

    def with_options(self, **changes: Any) -> Runner:
        """A copy of this runner with some :class:`SolverOptions` fields changed."""
        return Runner(
            self.grid,
            self.psf,
            backend=self.backend,
            max_iter=self.max_iter,
            options=replace(self.options, **changes),
        )

    def amplitude_optimizer(self, *, nonneg: bool = False) -> AmplitudeOptimizer:
        """The convex step alone, with this runner's grid, PSF and options."""
        return AmplitudeOptimizer(
            self.grid,
            self.psf,
            backend=self.backend,
            nonneg=nonneg,
            options=self.options,
        )

    def _kwargs(self, nx: int, *, batch: bool) -> dict[str, Any]:
        return {
            **self.grid.as_kwargs(nx),
            **self._psf.backend_kwargs(self.grid, nx),
            **self.options._backend_kwargs(self.backend, self.grid, batch=batch),
        }

    def _auto_regul(
        self, frame: np.ndarray, method: LambdaMethod | None, n_threads: int = 0
    ) -> tuple[np.ndarray, float]:
        """Background-subtracted frame and its automatically estimated λ."""
        return subtract_and_estimate(
            frame,
            self.psf,
            self.grid,
            "certificate" if method is None else method,
            make_runner=lambda _grid: self,
            n_threads=n_threads,
        )

    def __call__(
        self, acquis: npt.ArrayLike, regul: float | LambdaMethod | None = None
    ) -> Reconstruction:
        """Solve one ``(Ny, Nx)`` frame with regularisation ``regul``.

        ``regul`` is the L1 weight λ in the units of ``acquis``: the solver
        minimises ``½‖Φ(a, x) − acquis‖² + regul·‖a‖₁``. When ``regul`` is
        ``None`` or one of ``"auto"``, ``"certificate"``, ``"ebic"``, ``"cv"``,
        the 2-D background is first subtracted from ``acquis``, λ is estimated
        on the result via :func:`sfw.estimate_lambda`, and that subtracted
        frame is solved; the estimate is returned as ``Reconstruction.regul``.

        With a numeric ``regul``, ``acquis`` is solved **as given**: no
        background is removed, and a camera pedestal is then fitted with
        spurious atoms. Pass a frame from :func:`sfw.prepare_frame` (or
        synthetic, background-free data) in that case.
        """
        frame = as_frame(acquis, "acquis")
        if regul is None or isinstance(regul, str):
            frame, lam_val = self._auto_regul(frame, regul)
        else:
            lam_val = float(regul)
        res = self._ext.run_sfw(
            frame,
            lam_val,
            self.max_iter,
            **self._kwargs(frame.shape[1], batch=False),
        )
        return Reconstruction._from_backend(res, self.grid, frame.shape, lam_val)

    def run_batch(
        self,
        frames: npt.ArrayLike,
        reguls: npt.ArrayLike | LambdaMethod | None = None,
        *,
        n_threads: int = 0,
    ) -> list[Reconstruction]:
        """Solve ``(F, Ny, Nx)`` frames in parallel, one ``regul`` per frame.

        ``reguls`` may be a ``(F,)`` array of floats, ``None`` (automatic
        ``"certificate"`` per frame), or a method name (``"auto"``,
        ``"certificate"``, ``"ebic"``, ``"cv"``). ``n_threads=0`` uses every
        core. Frames are solved in float64. With automatic λ each frame is
        background-subtracted first, as in :meth:`__call__`; with numeric
        ``reguls`` the frames are solved as given. Each result's ``regul`` is
        the λ it was solved with.
        """
        stack = np.ascontiguousarray(frames, dtype=np.float64)
        if stack.ndim != 3:
            raise ValueError(f"frames must be 3-D (F, Ny, Nx), got shape {stack.shape}")
        kw = self._kwargs(stack.shape[2], batch=True)
        if reguls is None or isinstance(reguls, str):
            method = cast("LambdaMethod | None", reguls)
            pairs = [self._auto_regul(f, method, int(n_threads)) for f in stack]
            stack = np.ascontiguousarray([sub for sub, _ in pairs], dtype=np.float64)
            lam = np.array([value for _, value in pairs], dtype=np.float64)
        else:
            lam = np.ascontiguousarray(reguls, dtype=np.float64).reshape(-1)
        results = self._ext.run_sfw_batch(
            stack,
            lam,
            self.max_iter,
            n_threads=int(n_threads),
            **kw,
        )
        shape = (stack.shape[1], stack.shape[2])
        return [
            Reconstruction._from_backend(r, self.grid, shape, value)
            for r, value in zip(results, lam, strict=True)
        ]


class AmplitudeOptimizer:
    """The SFW convex step on its own: optimal amplitudes for fixed positions.

    Minimises ``½‖Φ(a, x) − acquis‖² + regul·‖a‖₁`` over ``a`` only. Useful to
    refit amplitudes after moving or merging atoms, or to score a support.
    Build it with :func:`create_amplitude_optimizer`.
    """

    def __init__(
        self,
        grid: Grid,
        psf: PSFLike,
        *,
        backend: Backend = "cpp",
        nonneg: bool = False,
        options: SolverOptions | None = None,
    ) -> None:
        self._runner = Runner(grid, psf, backend=backend, max_iter=0, options=options)
        self.nonneg = bool(nonneg)

    def __repr__(self) -> str:
        r = self._runner
        return (
            f"AmplitudeOptimizer(grid={r.grid!r}, psf={r.psf!r}, "
            f"backend={r.backend!r}, nonneg={self.nonneg})"
        )

    def __call__(
        self,
        acquis: npt.ArrayLike,
        positions: npt.ArrayLike,
        regul: float,
        a0: npt.ArrayLike | None = None,
    ) -> tuple[np.ndarray, float]:
        """Return ``(a, loss)`` for ``(K, 2)`` ``[y, x]`` positions in grid units.

        ``a0`` warm-starts the solve (default: all ones). With ``nonneg=True``
        the result is the minimiser over ``a >= 0``, not a clamped solution.
        """
        frame = as_frame(acquis, "acquis")
        kw = self._runner._kwargs(frame.shape[1], batch=False)
        kw.pop("tol", None)
        kw.pop("merge_dist", None)
        kw.pop("adaptive_seed", None)
        pos = np.asarray(positions, dtype=np.float64).reshape(-1, 2)
        a, loss = self._runner._ext.optimize_amplitudes(
            frame, pos, float(regul), a0=a0, nonneg=self.nonneg, **kw
        )
        return np.asarray(a), float(loss)


# ── factories ────────────────────────────────────────────────────────────────


def create_runner(
    grid: Grid,
    psf: PSFLike,
    *,
    backend: Backend = "cpp",
    max_iter: int = DEFAULT_MAX_ITER,
    options: SolverOptions | None = None,
) -> Runner:
    """Return a per-frame SFW solver.

    Parameters
    ----------
    grid : sfw.Grid
        Domain of the positions (origin and pixel pitch). :meth:`Grid.unit` is
        the well-conditioned default; convert positions afterwards.
    psf : GaussianPSF, KernelPSF or float
        The PSF. A float is a Gaussian width in ``grid`` units.
    backend : ``"cpp"`` (default) or ``"ceres"``
    max_iter : int
        Cap on SFW outer iterations, and so on atoms per frame. Frames that
        reach it report ``stop_reason == "max_iter"``.
    options : SolverOptions, optional
        Inner-solver settings.

    Returns
    -------
    Runner
        ``run(acquis, regul) -> Reconstruction``; ``run.run_batch`` solves a
        stack in parallel.
    """
    return Runner(grid, psf, backend=backend, max_iter=max_iter, options=options)


def create_amplitude_optimizer(
    grid: Grid,
    psf: PSFLike,
    *,
    backend: Backend = "cpp",
    nonneg: bool = False,
    options: SolverOptions | None = None,
) -> AmplitudeOptimizer:
    """Return the amplitude-only solver; see :class:`AmplitudeOptimizer`.

    ``grid``, ``psf``, ``backend`` and ``options`` are as in
    :func:`create_runner`. ``nonneg=True`` constrains ``a >= 0``.
    """
    return AmplitudeOptimizer(
        grid, psf, backend=backend, nonneg=nonneg, options=options
    )
