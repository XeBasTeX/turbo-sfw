"""NumPy mirror of the C++ forward model (``_cpp/forward_model.hpp``).

An atom's image is a smooth function of its continuous position:

- Gaussian PSF: the Gaussian evaluated at the atom's position, separably,
  cut off smoothly at ``reach = ceil(4 sigma)`` pixels;
- custom kernel: the cubic B-spline interpolant of the kernel, which passes
  through its samples.

At integer positions both equal :func:`PsfModel.stamp`, which the certificate
correlates with the residual. Positions here are in frame pixels.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.signal import fftconvolve

SPLINE_PAD = 3
"""Zeros added around a custom kernel before its B-spline prefilter."""


def _clamp_to_domain(p: float, n: int, margin: int | None) -> float:
    if margin is None:
        return p
    return float(np.clip(p, -margin, n - 1 + margin))


@dataclass(frozen=True)
class GaussianModel:
    """Gaussian of width ``sigma_px`` pixels (C++ ``GaussianProfile``)."""

    sigma_px: float

    @property
    def reach(self) -> int:
        return max(1, math.ceil(4.0 * self.sigma_px))

    def _profile(self, t: np.ndarray) -> np.ndarray:
        inv_two_s2 = 0.5 / self.sigma_px**2
        floor = math.exp(-((self.reach + 1.0) ** 2) * inv_two_s2)
        k = np.arange(-self.reach, self.reach + 1, dtype=np.float64)
        norm = 1.0 / float(np.sum(np.exp(-(k**2) * inv_two_s2) - floor))
        return np.maximum(np.exp(-(t**2) * inv_two_s2) - floor, 0.0) * norm

    def stamp(self) -> np.ndarray:
        """Unit-sum stamp at integer offsets in ``[-reach, reach]``."""
        v = self._profile(np.arange(-self.reach, self.reach + 1, dtype=np.float64))
        return np.outer(v, v)

    def render(
        self,
        a: np.ndarray,
        px: np.ndarray,
        shape: tuple[int, int],
        margin: tuple[int, int] | None = None,
    ) -> np.ndarray:
        ny, nx = shape
        rows = np.arange(ny, dtype=np.float64)
        cols = np.arange(nx, dtype=np.float64)
        out = np.zeros(shape, dtype=np.float64)
        for ak, (pi, pj) in zip(a, px, strict=True):
            pi = _clamp_to_domain(pi, ny, None if margin is None else margin[0])
            pj = _clamp_to_domain(pj, nx, None if margin is None else margin[1])
            out += ak * np.outer(self._profile(rows - pi), self._profile(cols - pj))
        return out


def _cubic_bspline(t: np.ndarray) -> np.ndarray:
    at = np.abs(t)
    return np.where(
        at < 1.0,
        2.0 / 3.0 - at**2 + 0.5 * at**3,
        np.where(at < 2.0, (2.0 - at) ** 3 / 6.0, 0.0),
    )


def _prefilter_rows(m: np.ndarray) -> np.ndarray:
    """Solve ``(c[i-1] + 4 c[i] + c[i+1]) / 6 = m[i]`` along axis 0, zero outside."""
    n = m.shape[0]
    cp = np.empty(n)
    for i in range(n):
        cp[i] = 1.0 / (4.0 - (cp[i - 1] if i > 0 else 0.0))
    d = 6.0 * np.array(m, dtype=np.float64)
    d[0] *= cp[0]
    for i in range(1, n):
        d[i] = (d[i] - d[i - 1]) * cp[i]
    for i in range(n - 2, -1, -1):
        d[i] -= cp[i] * d[i + 1]
    return d


@dataclass(frozen=True, eq=False)
class SplineModel:
    """Cubic B-spline interpolant of a custom kernel (C++ ``bspline_*``)."""

    coeffs: np.ndarray

    @classmethod
    def from_kernel(cls, kernel: np.ndarray) -> SplineModel:
        kernel = np.asarray(kernel, dtype=np.float64)
        if kernel.ndim != 2 or kernel.size == 0:
            raise ValueError("PSF kernel must be a non-empty 2-D array")
        total = float(kernel.sum())
        if not total > 0:
            raise ValueError("PSF kernel sums to zero")
        c = _prefilter_rows(_prefilter_rows(np.pad(kernel, SPLINE_PAD)).T).T
        # Unit sum: an atom's flux is then its amplitude at every position.
        return cls(c / c.sum())

    def stamp(self) -> np.ndarray:
        """The interpolant at integer offsets: the padded kernel, to within the
        unit-sum scaling, and a faint outer ring."""
        w = np.array([1.0, 4.0, 1.0]) / 6.0
        h, wd = self.coeffs.shape
        out = np.zeros((h + 2, wd + 2))
        for a in range(3):
            for b in range(3):
                out[a : a + h, b : b + wd] += w[a] * w[b] * self.coeffs
        return out

    def render(
        self,
        a: np.ndarray,
        px: np.ndarray,
        shape: tuple[int, int],
        margin: tuple[int, int] | None = None,
    ) -> np.ndarray:
        ny, nx = shape
        kh, kw = self.coeffs.shape
        cy, cx = kh // 2, kw // 2
        mrg = (None, None) if margin is None else margin
        pos = np.array(
            [
                (_clamp_to_domain(pi, ny, mrg[0]), _clamp_to_domain(pj, nx, mrg[1]))
                for pi, pj in np.reshape(px, (-1, 2))
            ]
        ).reshape(-1, 2)
        # A canvas wide enough for every node of every atom.
        out_y = int(
            max(0.0, -pos[:, 0].min(initial=0.0), pos[:, 0].max(initial=0.0) - ny)
        )
        out_x = int(
            max(0.0, -pos[:, 1].min(initial=0.0), pos[:, 1].max(initial=0.0) - nx)
        )
        my, mx = cy + 3 + out_y, cx + 3 + out_x
        canvas = np.zeros((ny + 2 * my, nx + 2 * mx))
        for ak, (pi, pj) in zip(a, pos, strict=True):
            bi = math.floor(pi) - 1
            bj = math.floor(pj) - 1
            wy = _cubic_bspline(pi - (bi + np.arange(4)))
            wx = _cubic_bspline(pj - (bj + np.arange(4)))
            for i in range(4):
                for j in range(4):
                    r0 = bi + i - cy + my
                    c0 = bj + j - cx + mx
                    canvas[r0 : r0 + kh, c0 : c0 + kw] += (
                        ak * wy[i] * wx[j] * self.coeffs
                    )
        return canvas[my : my + ny, mx : mx + nx]


PsfModel = GaussianModel | SplineModel


def atom_margin(sigma_px: float, stamp_shape: tuple[int, int]) -> tuple[int, int]:
    """How far atoms may sit outside the frame (C++ ``get_model``)."""
    want = max(1, math.ceil(2.0 * sigma_px))
    return (
        min(want, max(1, stamp_shape[0] // 2)),
        min(want, max(1, stamp_shape[1] // 2)),
    )


def adjoint_frame(frame: np.ndarray, stamp: np.ndarray) -> np.ndarray:
    """``Φ*(frame)`` over the frame pixels: ``frame`` correlated with ``stamp``.

    Matches ``ForwardModel::adj`` (cropped to the frame), with element
    ``(kh // 2, kw // 2)`` of the stamp as its centre.
    """
    ny, nx = frame.shape
    kh, kw = stamp.shape
    full = fftconvolve(frame, stamp[::-1, ::-1], mode="full")
    r0 = kh - 1 - kh // 2
    c0 = kw - 1 - kw // 2
    return np.asarray(full[r0 : r0 + ny, c0 : c0 + nx], dtype=np.float64)
