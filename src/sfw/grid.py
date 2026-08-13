"""Physical coordinate grid of a frame.

Replaces the loose ``gauche`` / ``droit`` scalar pair that used to be threaded
through every entry point.  Positions returned by the solver (``SFWResult.x``)
and the PSF width ``sigma`` both live in the units this object defines.

Why ``pitch`` and not ``droit``
-------------------------------
The backend derives the row-axis extent from the column-axis one so the pixel
pitch stays isotropic::

    range_x = droit - gauche
    range_y = range_x * Ny / Nx

so ``droit`` only means something once ``Nx`` is known: the same ``droit=1.0``
denotes a different physical pixel size on a 64-wide frame than on a 256-wide
one.  Storing the *pitch* instead makes the grid resolution-independent — one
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

To map positions back to pixel indices use ``sfw.render.measure_to_pixels``,
which also handles the row axis's ``[0, Ny/Nx]`` domain.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["Grid"]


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
    def from_bounds(cls, gauche: float, droit: float, Nx: int) -> Grid:
        """Build from the legacy ``(gauche, droit)`` pair for an ``Nx``-wide frame.

        ``droit`` maps to the *centre* of the last column, so the pitch spans
        ``Nx - 1`` gaps, matching ``pixel_scale_x = (Nx-1)/range_x`` in the
        backend.
        """
        if Nx < 2:
            raise ValueError(f"Nx must be >= 2, got {Nx}")
        if not droit > gauche:
            raise ValueError(f"droit must be > gauche, got {gauche!r}, {droit!r}")
        return cls(
            origin=float(gauche), pitch=(float(droit) - float(gauche)) / (Nx - 1)
        )

    @classmethod
    def unit(cls, Nx: int) -> Grid:
        """The historical normalised domain: ``gauche=0``, ``droit=1``."""
        return cls.from_bounds(0.0, 1.0, Nx)

    # ── derived geometry ─────────────────────────────────────────────────────

    def bounds(self, Nx: int) -> tuple[float, float]:
        """``(gauche, droit)`` for an ``Nx``-wide frame — what the backend wants."""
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

    # ── unit conversion ──────────────────────────────────────────────────────

    def sigma_from_px(self, sigma_px: float, Nx: int) -> float:
        """Convert a PSF width in pixels to this grid's physical units.

        Deliberately *not* ``sigma_px * pitch``.  The backend samples the PSF on
        a periodic grid of ``Nx`` points spanning ``range_x`` (``build_psf`` in
        ``cpp_sfw_common.hpp``), so one pixel of PSF width is ``range_x / Nx``,
        whereas positions are scattered with a pitch of ``range_x / (Nx-1)``.
        The two conventions differ by ``(Nx-1)/Nx`` — 0.4 % at Nx=256.  This
        reproduces the backend's convention exactly rather than papering over
        it; changing it would shift every existing reconstruction.
        """
        _, droit = self.bounds(Nx)
        return float(sigma_px) * (droit - self.origin) / Nx
