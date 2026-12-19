"""Backend-agnostic inner-solver settings (:class:`SolverOptions`)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from sfw._backends import load_backend
from sfw._validate import require_int, require_positive
from sfw.grid import Grid

# cppoptlib's compile-time memory, and Ceres's default.
_DEFAULT_LBFGS_MEMORY = 10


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
    adaptive_seed : bool
        Start each new source at its optimal amplitude, and when the certificate
        peaks on the same pixel twice in a row, retry once per frame with the
        existing sources fixed instead of stopping (default). Without it, a
        bright source wider than the PSF can end the solve ``"stalled"`` with
        ``max_eta`` well above 1 and most sources missing.
    dtype : ``"float64"`` or ``"float32"``
        Working precision. float32 is cpp-only and single-frame only.
    """

    lbfgs_maxiter: int = 200
    tol: float | None = None
    merge_dist_px: float | None = None
    line_search: str | None = None
    lbfgs_memory: int = _DEFAULT_LBFGS_MEMORY
    dtype: Literal["float64", "float32"] = "float64"
    adaptive_seed: bool = True

    def __post_init__(self) -> None:
        require_int("lbfgs_maxiter", self.lbfgs_maxiter, min_value=0)
        if self.tol is not None:
            require_positive("tol", self.tol, allow_zero=True)
        if self.merge_dist_px is not None:
            require_positive("merge_dist_px", self.merge_dist_px, allow_zero=True)
        require_int("lbfgs_memory", self.lbfgs_memory, min_value=1)
        if self.dtype not in ("float64", "float32"):
            raise ValueError(
                f"dtype must be 'float64' or 'float32', got {self.dtype!r}"
            )
        if self.line_search is not None:
            object.__setattr__(self, "line_search", self.line_search.lower())

    def _backend_kwargs(
        self, backend: str, grid: Grid, *, batch: bool
    ) -> dict[str, Any]:
        """Translate to the keyword arguments of ``backend``'s extension.

        Validated against the facts the extension itself exposes (accepted line
        searches, fixed L-BFGS memory, float32 support).
        """
        ext = load_backend(backend)
        kw: dict[str, Any] = {
            "lbfgs_maxiter": int(self.lbfgs_maxiter),
            "adaptive_seed": bool(self.adaptive_seed),
        }
        if self.tol is not None:
            kw["tol"] = float(self.tol)
        if self.merge_dist_px is not None:
            kw["merge_dist"] = float(self.merge_dist_px) * grid.pitch
        if self.line_search is not None:
            line_searches = tuple(ext.line_searches)
            if self.line_search not in line_searches:
                raise ValueError(
                    f"line_search for backend {backend!r} must be one of "
                    f"{line_searches}, got {self.line_search!r}"
                )
            kw["line_search"] = self.line_search.upper()
        fixed_memory = int(ext.fixed_lbfgs_memory)
        if not fixed_memory:
            kw["lbfgs_memory"] = int(self.lbfgs_memory)
        elif self.lbfgs_memory != fixed_memory:
            raise ValueError(
                f"the {backend} backend's L-BFGS memory is fixed at {fixed_memory}; "
                "use backend='ceres' to change it"
            )
        if self.dtype != "float64":
            if not ext.supports_float32 or batch:
                raise ValueError(
                    "dtype='float32' is only supported by single-frame cpp solves"
                )
            kw["dtype"] = self.dtype
        return kw
