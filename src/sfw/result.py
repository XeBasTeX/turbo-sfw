"""Backend-independent reconstruction results.

Both C++ backends return their own ``SFWResult`` type (module-local, so the two
extensions can coexist), with positions as a flat Python list. The public API
converts it straight away into :class:`Reconstruction`: plain NumPy arrays,
picklable, identical for every backend, and aware of the grid it lives on.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Literal, cast

import numpy as np

from sfw.grid import Grid

__all__ = ["Reconstruction", "StopReason"]

StopReason = Literal["certificate", "stalled", "max_iter"]
"""Why the SFW outer loop ended for a frame."""


def _readonly(arr: np.ndarray) -> np.ndarray:
    arr.setflags(write=False)
    return arr


@dataclass(frozen=True, eq=False)
class Reconstruction:
    """A recovered discrete measure for one frame.

    Attributes
    ----------
    a : (K,) float64
        Amplitudes.
    positions : (K, 2) float64
        ``[y, x]`` positions in ``grid`` units (row coordinate first). Atoms
        may lie up to 2 PSF sigmas outside the frame, where they explain light
        that a source just outside spills into it; see :meth:`in_frame`.
    grid : Grid
        Domain the positions are expressed in.
    shape : (Ny, Nx)
        Shape of the frame that was solved.
    stop_reason : str
        ``"certificate"`` (converged: dual certificate max <= 1), ``"stalled"``
        (the peak repeated or recovery stopped improving the fit) or
        ``"max_iter"`` (the iteration cap was reached: not converged).
    max_eta : float
        Signed dual-certificate maximum at the last check, divided by
        ``regul``: the frame is certified (no position is worth a new atom)
        when it is ``<= 1``.
    energy : (n_iter,) float64
        Objective value after each outer iteration.
    runtime : float
        Solver wall time in seconds, excluding FFT plan and PSF setup.
    regul : float
        The regularisation ``λ`` the frame was solved with, in the units of
        the solved frame (``nan`` when unknown). After ``run(frame)`` with
        automatic ``λ`` this is the estimated value.
    """

    a: np.ndarray
    positions: np.ndarray
    grid: Grid
    shape: tuple[int, int]
    stop_reason: StopReason
    max_eta: float = float("nan")
    energy: np.ndarray = field(default_factory=lambda: np.zeros(0))
    runtime: float = 0.0
    regul: float = float("nan")

    def __post_init__(self) -> None:
        a = np.array(self.a, dtype=np.float64).reshape(-1)
        pos = np.array(self.positions, dtype=np.float64).reshape(-1, 2)
        if len(a) != len(pos):
            raise ValueError(f"{len(a)} amplitudes but {len(pos)} positions")
        object.__setattr__(self, "a", _readonly(a))
        object.__setattr__(self, "positions", _readonly(pos))
        object.__setattr__(
            self, "energy", _readonly(np.array(self.energy, dtype=np.float64))
        )
        object.__setattr__(self, "shape", (int(self.shape[0]), int(self.shape[1])))
        object.__setattr__(self, "regul", float(self.regul))

    @property
    def n_spikes(self) -> int:
        """Number of recovered atoms, ``K``."""
        return len(self.a)

    @property
    def converged(self) -> bool:
        """False when the iteration cap, not the stopping rule, ended the solve."""
        return self.stop_reason != "max_iter"

    def to_pixels(self) -> np.ndarray:
        """``(K, 2)`` ``[row, col]`` positions in source-pixel coordinates."""
        return self.grid.to_pixels(self.positions, self.shape)

    def in_frame(self) -> np.ndarray:
        """``(K,)`` mask of atoms whose centre lies on the frame's pixels.

        A pixel covers half a pixel either side of its centre, so the frame
        spans ``[-0.5, N - 0.5)`` in pixel coordinates.
        """
        px = self.to_pixels()
        ny, nx = self.shape
        return (
            (px[:, 0] >= -0.5)
            & (px[:, 0] < ny - 0.5)
            & (px[:, 1] >= -0.5)
            & (px[:, 1] < nx - 0.5)
        )

    def cropped(self) -> Reconstruction:
        """Copy keeping only the atoms :meth:`in_frame`."""
        keep = self.in_frame()
        if keep.all():
            return self
        return replace(self, a=self.a[keep], positions=self.positions[keep])

    def scaled(self, factor: float) -> Reconstruction:
        """Copy in data units multiplied by ``factor``.

        Amplitudes and ``regul`` scale by ``factor``, energy by its square.
        """
        return replace(
            self,
            a=self.a * factor,
            energy=self.energy * factor**2,
            regul=self.regul * factor,
        )

    @classmethod
    def _from_backend(
        cls, res, grid: Grid, shape: tuple[int, int], regul: float
    ) -> Reconstruction:
        """Convert a C++ ``SFWResult``."""
        return cls(
            a=np.asarray(res.a, dtype=np.float64),
            positions=np.asarray(res.x, dtype=np.float64).reshape(-1, 2),
            grid=grid,
            shape=shape,
            stop_reason=cast("StopReason", str(res.stop_reason)),
            max_eta=float(res.max_eta),
            energy=np.asarray(res.energy, dtype=np.float64),
            runtime=float(res.runtime),
            regul=float(regul),
        )
