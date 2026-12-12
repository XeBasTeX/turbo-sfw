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

import warnings
from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np

from sfw._backends import load_backend
from sfw.grid import Grid
from sfw.psf import GaussianPSF, KernelPSF, PSFLike
from sfw.result import Reconstruction

__all__ = [
    "AmplitudeOptimizer",
    "Runner",
    "SolverOptions",
    "create_amplitude_optimizer",
    "create_runner",
]

Backend = Literal["cpp", "ceres"]

DEFAULT_MAX_ITER = 160

_LINE_SEARCHES = {
    "cpp": ("more_thuente", "hager_zhang"),
    "ceres": ("cubic", "quadratic", "bisection"),
}
_CPP_LBFGS_MEMORY = 10  # compile-time constant of the cppoptlib backend


@dataclass(frozen=True)
class SolverOptions:
    """Inner-solver settings shared by both backends.

    Parameters
    ----------
    lbfgs_maxiter : int
        Maximum L-BFGS iterations per convex and joint step.
    tol : float, optional
        Atoms with amplitude at or below ``tol`` are pruned. ``None`` keeps the
        backend default (``1e-10`` for cpp, ``1e-5`` for ceres).
    merge_dist_px : float, optional
        Atoms closer than this, in source pixels, are merged. ``None`` merges
        within half the PSF width.
    line_search : str, optional
        cpp: ``"more_thuente"`` (default) or ``"hager_zhang"`` (more robust at
        the L1 kink, slower). ceres: the Wolfe interpolation, ``"cubic"``
        (default), ``"quadratic"`` or ``"bisection"``.
    lbfgs_memory : int
        L-BFGS history length. Only ceres can change it; cpp is fixed at 10.
    dtype : ``"float64"`` or ``"float32"``
        Working precision. float32 is cpp-only and single-frame only.
    """

    lbfgs_maxiter: int = 50
    tol: float | None = None
    merge_dist_px: float | None = None
    line_search: str | None = None
    lbfgs_memory: int = _CPP_LBFGS_MEMORY
    dtype: Literal["float64", "float32"] = "float64"

    def __post_init__(self) -> None:
        if int(self.lbfgs_maxiter) != self.lbfgs_maxiter or self.lbfgs_maxiter < 0:
            raise ValueError(
                f"lbfgs_maxiter must be an int >= 0, got {self.lbfgs_maxiter!r}"
            )
        if self.tol is not None and not (np.isfinite(self.tol) and self.tol >= 0.0):
            raise ValueError(f"tol must be finite and >= 0, got {self.tol!r}")
        if self.merge_dist_px is not None and not (
            np.isfinite(self.merge_dist_px) and self.merge_dist_px >= 0.0
        ):
            raise ValueError(
                f"merge_dist_px must be finite and >= 0, got {self.merge_dist_px!r}"
            )
        if int(self.lbfgs_memory) != self.lbfgs_memory or self.lbfgs_memory <= 0:
            raise ValueError(
                f"lbfgs_memory must be an int > 0, got {self.lbfgs_memory!r}"
            )
        if self.dtype not in ("float64", "float32"):
            raise ValueError(
                f"dtype must be 'float64' or 'float32', got {self.dtype!r}"
            )
        if self.line_search is not None:
            object.__setattr__(self, "line_search", self.line_search.lower())

    def _backend_kwargs(
        self, backend: str, grid: Grid, *, batch: bool
    ) -> dict[str, Any]:
        """Translate to the keyword arguments of ``backend``'s extension."""
        kw: dict[str, Any] = {"lbfgs_maxiter": int(self.lbfgs_maxiter)}
        if self.tol is not None:
            kw["tol"] = float(self.tol)
        if self.merge_dist_px is not None:
            kw["merge_dist"] = float(self.merge_dist_px) * grid.pitch
        if self.line_search is not None:
            if self.line_search not in _LINE_SEARCHES[backend]:
                raise ValueError(
                    f"line_search for backend {backend!r} must be one of "
                    f"{_LINE_SEARCHES[backend]}, got {self.line_search!r}"
                )
            key = "line_search" if backend == "cpp" else "line_search_interpolation"
            kw[key] = self.line_search.upper()
        if backend == "cpp" and self.lbfgs_memory != _CPP_LBFGS_MEMORY:
            raise ValueError(
                f"the cpp backend's L-BFGS memory is fixed at {_CPP_LBFGS_MEMORY}; "
                "use backend='ceres' to change it"
            )
        if backend == "ceres":
            kw["lbfgs_memory"] = int(self.lbfgs_memory)
        if self.dtype != "float64":
            if backend != "cpp" or batch:
                raise ValueError(
                    "dtype='float32' is only supported by single-frame cpp solves"
                )
            kw["dtype"] = self.dtype
        return kw


def _psf_kwargs(psf: PSFLike, grid: Grid, nx: int) -> dict[str, Any]:
    """``sigma`` (grid units) and the optional ``psf`` stamp for the backend."""
    if isinstance(psf, GaussianPSF):
        return {"sigma": grid.sigma_from_px(psf.sigma_px, nx)}
    if isinstance(psf, KernelPSF):
        return {"sigma": grid.sigma_from_px(psf.sigma_px, nx), "psf": psf.stamp}
    if isinstance(psf, (int, float, np.floating)) and not isinstance(psf, bool):
        return {"sigma": float(psf)}
    raise TypeError(
        f"psf must be a GaussianPSF, KernelPSF or a sigma in grid units, got "
        f"{type(psf).__name__}"
    )


def _frame(acquis) -> np.ndarray:
    arr = np.asarray(acquis)
    if arr.ndim != 2:
        raise ValueError(f"acquis must be 2-D (Ny, Nx), got shape {arr.shape}")
    return arr


class Runner:
    """Per-frame SFW solver bound to a grid, a PSF and a backend.

    Build it with :func:`create_runner`. Calling it solves one frame; the PSF
    width in grid units is resolved from each frame's width, so one runner
    serves frames of any (even) shape.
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
        if int(max_iter) != max_iter or max_iter < 0:
            raise ValueError(f"max_iter must be an int >= 0, got {max_iter!r}")
        self.grid = grid
        self.psf = psf
        self.backend = backend
        self.max_iter = int(max_iter)
        self.options = SolverOptions() if options is None else options
        self._ext = load_backend(backend)
        _psf_kwargs(psf, grid, 2)  # fail now, not on the first frame
        self.options._backend_kwargs(backend, grid, batch=False)

    def __repr__(self) -> str:
        return (
            f"Runner(grid={self.grid!r}, psf={self.psf!r}, backend={self.backend!r}, "
            f"max_iter={self.max_iter})"
        )

    def _kwargs(self, nx: int, *, batch: bool) -> dict[str, Any]:
        gauche, droit = self.grid.bounds(nx)
        return {
            "gauche": gauche,
            "droit": droit,
            **_psf_kwargs(self.psf, self.grid, nx),
            **self.options._backend_kwargs(self.backend, self.grid, batch=batch),
        }

    def __call__(self, acquis, regul: float) -> Reconstruction:
        """Solve one ``(Ny, Nx)`` frame with regularisation ``regul``.

        ``regul`` is the L1 weight λ in the units of ``acquis``: the solver
        minimises ``½‖Φ(a, x) − acquis‖² + regul·‖a‖₁``.
        """
        frame = _frame(acquis)
        res = self._ext.run_sfw(
            frame,
            float(regul),
            self.max_iter,
            **self._kwargs(frame.shape[1], batch=False),
        )
        return Reconstruction._from_backend(res, self.grid, frame.shape)

    def run_batch(self, frames, reguls, *, n_threads: int = 0) -> list[Reconstruction]:
        """Solve ``(F, Ny, Nx)`` frames in parallel, one ``regul`` per frame.

        ``n_threads=0`` uses every core. Frames are solved in float64.
        """
        stack = np.ascontiguousarray(frames, dtype=np.float64)
        if stack.ndim != 3:
            raise ValueError(f"frames must be 3-D (F, Ny, Nx), got shape {stack.shape}")
        lam = np.ascontiguousarray(reguls, dtype=np.float64).reshape(-1)
        results = self._ext.run_sfw_batch(
            stack,
            lam,
            self.max_iter,
            n_threads=int(n_threads),
            **self._kwargs(stack.shape[2], batch=True),
        )
        shape = (stack.shape[1], stack.shape[2])
        return [Reconstruction._from_backend(r, self.grid, shape) for r in results]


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
        self, acquis, positions, regul: float, a0=None
    ) -> tuple[np.ndarray, float]:
        """Return ``(a, loss)`` for ``(K, 2)`` ``[y, x]`` positions in grid units.

        ``a0`` warm-starts the solve (default: all ones). With ``nonneg=True``
        the result is the minimiser over ``a >= 0``, not a clamped solution.
        """
        frame = _frame(acquis)
        kw = self._runner._kwargs(frame.shape[1], batch=False)
        kw.pop("tol", None)
        kw.pop("merge_dist", None)
        pos = np.asarray(positions, dtype=np.float64).reshape(-1, 2)
        a, loss = self._runner._ext.optimize_amplitudes(
            frame, pos, float(regul), a0=a0, nonneg=self.nonneg, **kw
        )
        return np.asarray(a), float(loss)


# ── factories ────────────────────────────────────────────────────────────────

# Keyword arguments the pre-SolverOptions API forwarded to the extension.
_LEGACY_OPTION_KEYS = {
    "lbfgs_maxiter",
    "lbfgs_memory",
    "tol",
    "merge_dist",
    "dtype",
    "line_search",
    "line_search_interpolation",
    "max_spikes",
}


def _resolve_legacy(
    caller: str,
    grid: Any,
    psf: Any,
    legacy_args: tuple,
    kwargs: dict[str, Any],
    options: SolverOptions | None,
) -> tuple[Grid, PSFLike, SolverOptions | None, int | None]:
    """Map deprecated call forms onto ``(grid, psf, options, max_iter)``.

    Handles the v0.1 positional ``(Ny, Nx, gauche, droit, sigma)`` signature
    and solver options passed as loose keywords.
    """
    if not isinstance(grid, Grid):
        args = (grid, psf, *legacy_args)
        if len(args) != 5:
            raise TypeError(
                f"{caller}() expects (grid, psf); the deprecated form takes "
                f"(Ny, Nx, gauche, droit, sigma), got {len(args)} positional arguments"
            )
        _ny, nx, gauche, droit, sigma = args
        warnings.warn(
            f"{caller}(Ny, Nx, gauche, droit, sigma) is deprecated; use "
            f"{caller}(Grid.from_bounds(gauche, droit, Nx), psf).",
            DeprecationWarning,
            stacklevel=3,
        )
        grid, psf = Grid.from_bounds(gauche, droit, int(nx)), float(sigma)
    elif legacy_args:
        raise TypeError(f"{caller}() takes 2 positional arguments (grid, psf)")
    if psf is None:
        raise TypeError(f"{caller}() missing required argument: 'psf'")

    options, max_iter = _legacy_options(caller, kwargs, grid, options)
    return grid, psf, options, max_iter


def _legacy_options(
    caller: str, kwargs: dict[str, Any], grid: Grid, options: SolverOptions | None
) -> tuple[SolverOptions | None, int | None]:
    """Fold deprecated loose solver keywords into ``(options, max_iter)``."""
    unknown = set(kwargs) - _LEGACY_OPTION_KEYS
    if unknown:
        raise TypeError(
            f"{caller}() got unexpected keyword arguments {sorted(unknown)}"
        )
    kwargs = dict(kwargs)
    max_iter = kwargs.pop("max_spikes", None)
    if max_iter is not None:
        warnings.warn(
            f"{caller}(max_spikes=...) is deprecated; use max_iter=...",
            DeprecationWarning,
            stacklevel=4,
        )
    if kwargs:
        warnings.warn(
            f"passing {sorted(kwargs)} to {caller}() is deprecated; pass "
            "options=sfw.SolverOptions(...) instead.",
            DeprecationWarning,
            stacklevel=4,
        )
        fields: dict[str, Any] = {}
        for key, value in kwargs.items():
            if key == "merge_dist":
                fields["merge_dist_px"] = None if value < 0 else value / grid.pitch
            elif key == "line_search_interpolation":
                fields["line_search"] = value
            else:
                fields[key] = value
        options = replace(options or SolverOptions(), **fields)
    return options, max_iter


def create_runner(
    grid: Grid,
    psf: PSFLike | None = None,
    *legacy_args: Any,
    backend: Backend = "cpp",
    max_iter: int = DEFAULT_MAX_ITER,
    options: SolverOptions | None = None,
    **legacy_kwargs: Any,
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

    The deprecated v0.1 form ``create_runner(Ny, Nx, gauche, droit, sigma)``
    and loose solver keywords (``max_spikes=``, ``lbfgs_maxiter=``, ...) still
    work and emit a ``DeprecationWarning``.
    """
    grid, psf, options, legacy_max = _resolve_legacy(
        "create_runner", grid, psf, legacy_args, legacy_kwargs, options
    )
    if legacy_max is not None:
        max_iter = legacy_max
    return Runner(grid, psf, backend=backend, max_iter=max_iter, options=options)


def create_amplitude_optimizer(
    grid: Grid,
    psf: PSFLike | None = None,
    *legacy_args: Any,
    backend: Backend = "cpp",
    nonneg: bool = False,
    options: SolverOptions | None = None,
    **legacy_kwargs: Any,
) -> AmplitudeOptimizer:
    """Return the amplitude-only solver; see :class:`AmplitudeOptimizer`.

    ``grid``, ``psf``, ``backend`` and ``options`` are as in
    :func:`create_runner`. ``nonneg=True`` constrains ``a >= 0``.
    """
    grid, psf, options, _ = _resolve_legacy(
        "create_amplitude_optimizer", grid, psf, legacy_args, legacy_kwargs, options
    )
    return AmplitudeOptimizer(
        grid, psf, backend=backend, nonneg=nonneg, options=options
    )
