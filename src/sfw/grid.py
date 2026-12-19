"""Physical coordinate grid of a frame.

Replaces the loose ``gauche`` / ``droit`` scalar pair that used to be threaded
through every entry point.  Positions returned by the solver (``Reconstruction.positions``)
and the PSF width ``sigma`` both live in the units this object defines.

Why ``pitch`` and not ``droit``
-------------------------------
The backend derives the row-axis extent from the column-axis one so the pixel
pitch stays isotropic::

    range_x = droit - gauche
    range_y = range_x * Ny / Nx

so ``droit`` only means something once ``Nx`` is known: the same ``droit=1.0``
denotes a different physical pixel size on a 64-wide frame than on a 256-wide
one.  Storing the *pitch* instead makes the grid resolution-independent: one
``Grid`` can be reused across frame sizes and ``sigma`` keeps its meaning.
``bounds()`` recovers ``(gauche, droit)`` for whatever ``Nx`` is at hand.

Choosing a pitch
----------------
Prefer :meth:`Grid.unit` (the normalised ``[0, 1]`` domain) for *solving*, and
convert the resulting positions afterwards.  The solver is not scale-invariant:
L-BFGS optimises positions in grid units, so a domain many orders of magnitude
from O(1) is differently conditioned even at identical ``sigma`` in pixels.
Measured on a 64x64 synthetic frame, ``pitch=1/63`` and ``pitch=100`` (same
sigma_px=1.47, same merge distance in pixels) recovered 5 vs. 8 atoms, with the
shared atoms agreeing to ~0.05 px.  A physical pitch is well suited to
*expressing* results in nm; it is not free to solve in.

To map positions to pixel indices use :meth:`Grid.to_pixels` (or
``Reconstruction.to_pixels``), which also handles the row axis's
``[0, Ny/Nx]`` domain.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["Grid", "resolve_grid"]


def _frame_shape(shape) -> tuple[int, int]:
    ny, nx = (int(n) for n in tuple(shape)[-2:])
    if ny < 2 or nx < 2:
        raise ValueError(f"frame shape must be at least 2x2, got {(ny, nx)}")
    return ny, nx


@dataclass(frozen=True)
class Grid:
    """Origin and pixel pitch of the physical domain a frame is mapped onto.

    Parameters
    ----------
    origin : float
        Physical coordinate of pixel 0 on both axes (the old ``gauche``).
    pitch : float
        Physical units per pixel step. Must be > 0.

    Examples
    --------
    >>> grid = Grid.unit(Nx=256)          # the historical [0, 1]^2 domain
    >>> grid.bounds(Nx=256)
    (0.0, 1.0)
    >>> Grid(origin=0.0, pitch=100.0).bounds(Nx=64)   # 100 nm pixels
    (0.0, 6300.0)
    """

    origin: float = 0.0
    pitch: float = 1.0

    def __post_init__(self) -> None:
        if not self.pitch > 0.0:
            raise ValueError(f"pitch must be > 0, got {self.pitch!r}")

    # ── constructors ─────────────────────────────────────────────────────────

    @classmethod
    def from_bounds(cls, first: float, last: float, Nx: int) -> Grid:
        """Grid whose first and last column centres of an ``Nx``-wide frame are
        at ``first`` and ``last``.

        The pitch spans ``Nx - 1`` gaps, matching ``pixel_scale_x =
        (Nx-1)/range_x`` in the backend. :meth:`bounds` is the inverse.
        """
        if Nx < 2:
            raise ValueError(f"Nx must be >= 2, got {Nx}")
        if not last > first:
            raise ValueError(f"last must be > first, got {first!r}, {last!r}")
        return cls(origin=float(first), pitch=(float(last) - float(first)) / (Nx - 1))

    @classmethod
    def unit(cls, Nx: int) -> Grid:
        """The normalised domain: columns of an ``Nx``-wide frame span ``[0, 1]``."""
        return cls.from_bounds(0.0, 1.0, Nx)

    # ── derived geometry ─────────────────────────────────────────────────────

    def bounds(self, Nx: int) -> tuple[float, float]:
        """``(first, last)`` column-centre coordinates of an ``Nx``-wide frame
        (the backend's ``gauche`` / ``droit``)."""
        if Nx < 2:
            raise ValueError(f"Nx must be >= 2, got {Nx}")
        return self.origin, self.origin + self.pitch * (Nx - 1)

    def row_bound(self, Ny: int, Nx: int) -> float:
        """Upper bound of the row (y) axis, which the backend derives as
        ``gauche + (droit-gauche)*Ny/Nx`` rather than reusing ``droit``.

        Note this is ``pitch * (Nx-1) * Ny/Nx``, not ``pitch * (Ny-1)``: the two
        agree exactly only for square frames. See :meth:`sigma_from_px`.
        """
        _, droit = self.bounds(Nx)
        return self.origin + (droit - self.origin) * Ny / Nx

    def as_kwargs(self, Nx: int) -> dict[str, float]:
        """``{"gauche": ..., "droit": ...}`` to splat into the C++ entry points."""
        gauche, droit = self.bounds(Nx)
        return {"gauche": gauche, "droit": droit}

    # ── position conversion ──────────────────────────────────────────────────

    def to_pixels(self, positions, shape: tuple[int, int]) -> np.ndarray:
        """Map ``(K, 2)`` ``[y, x]`` positions to continuous ``[row, col]`` pixels.

        Uses the backend's convention: pixel centres ``0 .. N-1`` span the
        column axis ``[origin, origin + pitch*(Nx-1)]`` and the row axis
        ``[origin, row_bound(Ny, Nx)]``. For a rectangular frame the row step
        therefore differs slightly from ``pitch`` (see :meth:`row_bound`).
        """
        ny, nx = _frame_shape(shape)
        pos = np.asarray(positions, dtype=np.float64).reshape(-1, 2)
        range_y = self.row_bound(ny, nx) - self.origin
        rows = (pos[:, 0] - self.origin) * (ny - 1) / range_y
        cols = (pos[:, 1] - self.origin) / self.pitch
        return np.column_stack((rows, cols))

    def from_pixels(self, pixels, shape: tuple[int, int]) -> np.ndarray:
        """Inverse of :meth:`to_pixels`: ``[row, col]`` pixels to ``[y, x]``."""
        ny, nx = _frame_shape(shape)
        px = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
        range_y = self.row_bound(ny, nx) - self.origin
        ys = self.origin + px[:, 0] * range_y / (ny - 1)
        xs = self.origin + px[:, 1] * self.pitch
        return np.column_stack((ys, xs))

    # ── unit conversion ──────────────────────────────────────────────────────

    def sigma_from_px(self, sigma_px: float, Nx: int) -> float:
        """Convert a PSF width in pixels to this grid's physical units.

        Deliberately *not* ``sigma_px * pitch``.  The backend samples the PSF on
        ``Nx`` points per ``range_x`` (``get_model`` in ``_cpp/forward_model.hpp``),
        so one pixel of PSF width is ``range_x / Nx``,
        whereas positions are scattered with a pitch of ``range_x / (Nx-1)``.
        The two conventions differ by a factor ``(Nx-1)/Nx``, 0.4 % at Nx=256.  This
        reproduces the backend's convention exactly rather than papering over
        it; changing it would shift every existing reconstruction.
        """
        _, droit = self.bounds(Nx)
        return float(sigma_px) * (droit - self.origin) / Nx

    def sigma_to_px(self, sigma: float, Nx: int) -> float:
        """Inverse of :meth:`sigma_from_px`."""
        _, droit = self.bounds(Nx)
        return float(sigma) * Nx / (droit - self.origin)


def resolve_grid(grid: Grid | None, nx: int) -> Grid:
    """``grid``, or :meth:`Grid.unit` for an ``nx``-wide frame when ``None``."""
    if grid is None:
        return Grid.unit(nx)
    if not isinstance(grid, Grid):
        raise TypeError(f"grid must be a sfw.Grid, got {type(grid).__name__}")
    return grid
