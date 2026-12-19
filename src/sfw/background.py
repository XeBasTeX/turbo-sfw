"""2-D deterministic spatial background and noise estimation for SMLM and astronomy frames."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
from scipy.ndimage import gaussian_filter, percentile_filter, zoom

from sfw._validate import as_frame, require_positive

__all__ = ["BackgroundEstimate", "estimate_background"]

MIN_NOISE = 1e-12
"""Noise floor below which a frame counts as noiseless; a blank frame still
needs a strictly positive regularisation for the solver to accept it."""


@dataclass(frozen=True, eq=False)
class BackgroundEstimate:
    """Deterministic 2-D background surface ``B(r, c)`` and residual noise RMS.

    Attributes
    ----------
    level : float
        Spatial median of ``map``.
    noise_std : float
        Per-pixel RMS of the stochastic noise after subtracting ``map``.
    map : (Ny, Nx) ndarray
        Read-only 2-D deterministic background surface. Subtract ``bg.map``
        (rather than the scalar ``bg.level``) so smooth illumination gradients
        and out-of-focus autofluorescence halos are not fitted with atoms or
        folded into ``λ``.
    """

    level: float
    noise_std: float
    map: np.ndarray = field(repr=False)


# Gaussian consistency factor of the median absolute deviation.
_MAD_TO_SIGMA = 1.4826
# Background scale relative to the PSF width, and its floor in pixels.
_BG_SCALE_PER_SIGMA = 3.5
_MIN_BG_SCALE_PX = 7.0
# Half-width of the coarse percentile window, relative to the PSF width.
_WINDOW_PER_SIGMA = 2.5
_MIN_WINDOW_PX = 5.0
_COARSE_PERCENTILE = 25.0
_N_REFINE = 4
# Soft outlier weights: 1 up to (3.5 - 1.5)·s above the median, 0 beyond 3.5·s.
_WEIGHT_CUTOFF = 3.5
_WEIGHT_RAMP = 1.5
# Asymmetric inlier clip [-2.5 s, +2.0 s] for the final offset, and the bias
# Phi^-1((Phi(2.0) + Phi(-2.5)) / 2) it introduces on pure Gaussian noise.
_CLIP_LO = 2.5
_CLIP_HI = 2.0
_CLIP_BIAS = 0.020731
# Share of pixels tied at the minimum above which a frame may be degenerate.
_TIED_FLOOR_FRACTION = 0.25


def _trimmed_moments(res: np.ndarray) -> tuple[float, float, float]:
    """Mean, std and lag-1 correlation of ``res`` below its 99th percentile."""
    keep = res <= np.quantile(res, 0.99)
    mean = float(res[keep].mean())
    c = res - mean
    var = float(np.mean(c[keep] ** 2))
    if var <= 0.0:
        return mean, 0.0, 0.0
    cov_y = float(np.mean((c[1:] * c[:-1])[keep[1:] & keep[:-1]]))
    cov_x = float(np.mean((c[:, 1:] * c[:, :-1])[keep[:, 1:] & keep[:, :-1]]))
    return mean, float(np.sqrt(var)), 0.5 * (cov_y + cov_x) / var


def _lower_spread(res: np.ndarray, center: float) -> float | None:
    """Gaussian-consistent spread of the values at or below ``center``, or
    ``None`` when fewer than 8 values lie there."""
    below = res[res <= center]
    if below.size < 8:
        return None
    return _MAD_TO_SIGMA * float(np.median(center - below))


def _negative_half_mad(res: np.ndarray) -> float:
    """Gaussian-consistent spread of the values at or below the median."""
    med = float(np.median(res))
    spread = _lower_spread(res, med)
    if spread is not None:
        return spread
    return _MAD_TO_SIGMA * float(np.median(np.abs(res - med)))


def _coarse_background(
    work: np.ndarray, sigma_px: float, sigma_bg: float
) -> np.ndarray:
    """Smoothed 25th-percentile opening: rejects emitters, even dense ones."""
    ny, nx = work.shape
    w_half = max(_WINDOW_PER_SIGMA * sigma_px, _MIN_WINDOW_PX)
    stride = 2 if min(ny, nx) >= 32 else 1
    coarse = work[::stride, ::stride]
    w_px = max(int(2 * np.ceil(w_half / stride)) + 1, 5)
    q_size = (min(w_px, coarse.shape[0]), min(w_px, coarse.shape[1]))
    q = percentile_filter(coarse, _COARSE_PERCENTILE, size=q_size, mode="nearest")
    q = gaussian_filter(q, sigma=sigma_bg / stride, mode="nearest")
    if stride == 1:
        return np.asarray(q, dtype=np.float64)
    zoomed = zoom(q, (ny / coarse.shape[0], nx / coarse.shape[1]), order=3)
    return np.asarray(zoomed[:ny, :nx], dtype=np.float64)


def _is_degenerate(arr: np.ndarray, res: np.ndarray) -> bool:
    """Whether median statistics collapse: many pixels tie at the floor
    (quantised or clipped data) and the residual is spatially uncorrelated.

    Correlation separates this from noiseless images, whose floor is also
    flat but whose PSF tails are smooth.
    """
    if float(np.mean(arr == arr.min())) <= _TIED_FLOOR_FRACTION:
        return False
    _, std, corr = _trimmed_moments(res)
    return corr < 0.5 and _negative_half_mad(res) < 0.5 * std


def _noise_spread(res: np.ndarray, degenerate: bool) -> float:
    return _trimmed_moments(res)[1] if degenerate else _negative_half_mad(res)


def _refine(
    work: np.ndarray, b: np.ndarray, sigma_bg: float, degenerate: bool
) -> tuple[np.ndarray, float]:
    """Iterated boosted twicing ``B <- B + G(w·(work - B)) / G(w)``.

    Continuous soft outlier weights ``w`` remove curvature and boundary bias
    on smooth gradients and halos without absorbing positive emitters.
    Returns the refined background and the last noise spread.
    """
    sigma_noise = 0.0
    for _ in range(_N_REFINE):
        res = work - b
        med = float(np.median(res))
        s = _noise_spread(res, degenerate)
        sigma_noise = s
        if s <= 0.0:
            return b + med, sigma_noise
        w = np.clip((_WEIGHT_CUTOFF * s - (res - med)) / (_WEIGHT_RAMP * s), 0.0, 1.0)
        if float(w.sum()) < 16.0:
            return b + med, sigma_noise
        den = np.maximum(gaussian_filter(w, sigma=sigma_bg, mode="nearest"), 1e-12)
        b = b + gaussian_filter((work - b) * w, sigma=sigma_bg, mode="nearest") / den
    return b, sigma_noise


def _debias(
    work: np.ndarray, b: np.ndarray, sigma_noise: float, degenerate: bool
) -> tuple[np.ndarray, float, bool]:
    """Shift ``b`` so the residual's clipped inliers centre on 0, and re-measure
    the noise. Returns ``(b, sigma_noise, shifted)``."""
    res = work - b
    med = float(np.median(res))
    s = _lower_spread(res, med)
    s = sigma_noise if s is None else s
    if s <= 0.0:
        return b, sigma_noise, False

    centered = res - med
    inliers = res[(centered >= -_CLIP_LO * s) & (centered <= _CLIP_HI * s)]
    if degenerate:
        offset = _trimmed_moments(res)[0]
    elif inliers.size >= 16:
        offset = float(np.median(inliers)) + _CLIP_BIAS * s
    else:
        offset = med
    b = b + offset

    res = work - b
    if degenerate:
        sigma_noise = _trimmed_moments(res)[1]
    else:
        spread = _lower_spread(res, 0.0)
        sigma_noise = sigma_noise if spread is None else spread
    return b, sigma_noise, True


def _garrote(b: np.ndarray, sigma_noise: float, sigma_bg: float) -> np.ndarray:
    """Per-pixel non-negative garrote toward the spatial median.

    White noise ripples (e.g. around bright emitters on a flat pedestal)
    collapse to an exact constant, while deviations well above that floor,
    including halos covering a small part of the frame, are kept almost
    unchanged.
    """
    b_med = float(np.median(b))
    dev = b - b_med
    threshold = 2.0 * _WEIGHT_CUTOFF * sigma_noise / sigma_bg
    ratio = threshold / np.maximum(np.abs(dev), 1e-300)
    return b_med + dev * np.clip(1.0 - ratio**2, 0.0, 1.0)


def estimate_background(
    frame: npt.ArrayLike, *, sigma_px: float = 1.5
) -> BackgroundEstimate:
    """Decompose a 2-D frame into a smooth deterministic background and noise RMS.

    Models ``frame = B(r, c) + Φ(m)(r, c) + ε(r, c)`` where ``B`` varies on
    spatial scales wider than a PSF (``σ_bg = max(3.5 · sigma_px, 7)`` px):

    1. A coarse 25th-percentile opening rejects positive emitters even in
       high-density regions where overlapping PSF wings cover most of a box.
    2. Four reweighted normalised Gaussian passes ``B += G(w · r) / G(w)``,
       with soft weights ``w`` that drop emitter pixels of the residual ``r``,
       remove quantile bias locally and interpolate ``B`` smoothly underneath
       emitter clusters without eroding source flux.
    3. ``B`` is shifted so the clipped residual inliers centre on zero, and a
       garrote toward its median flattens leftover white-noise ripples.
    4. ``noise_std`` is measured from the negative half-MAD of ``frame - B``,
       shielding it from faint positive PSF tails. On low-count or zero-clipped
       frames, where most pixels tie at the floor and that spread degenerates,
       the standard deviation below the 99th percentile is used instead.

    Structure about as narrow as the background scale (for example a halo of
    8-10 px at the default ``sigma_px``) is only partly removed.

    Parameters
    ----------
    frame : (Ny, Nx) array-like
        Input 2-D frame.
    sigma_px : float
        Assumed PSF Gaussian width in pixels (default 1.5); sets the spatial
        scale ``max(3.5 · sigma_px, 7)`` of ``B(r, c)`` so wide PSFs are not
        absorbed into the background.

    Returns
    -------
    BackgroundEstimate
        ``.map`` (2-D deterministic surface), ``.level`` (its median), and
        ``.noise_std`` (residual white-noise RMS).
    """
    require_positive("sigma_px", sigma_px)
    arr = as_frame(frame, dtype=np.float64, min_size=2, finite=True)
    sigma_px = float(sigma_px)

    c0 = float(np.median(arr))
    work = arr - c0
    sigma_bg = max(_BG_SCALE_PER_SIGMA * sigma_px, _MIN_BG_SCALE_PX)

    b = _coarse_background(work, sigma_px, sigma_bg)
    degenerate = _is_degenerate(arr, work - b)
    b, sigma_noise = _refine(work, b, sigma_bg, degenerate)
    if sigma_noise > 0.0:
        b, sigma_noise, shifted = _debias(work, b, sigma_noise, degenerate)
        if shifted:
            b = _garrote(b, sigma_noise, sigma_bg)

    b_out = np.ascontiguousarray(b + c0, dtype=np.float64)
    b_out.setflags(write=False)
    return BackgroundEstimate(
        level=float(np.median(b_out)),
        noise_std=float(sigma_noise),
        map=b_out,
    )
