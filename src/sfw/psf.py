"""Point-spread functions: the PSF models the solvers take, and estimators.

A PSF is passed to :func:`sfw.create_runner` and :func:`sfw.reconstruct_stack`
as one of:

- :class:`GaussianPSF`: an isotropic Gaussian, width in *source pixels*;
- :class:`KernelPSF`: a sampled stamp (e.g. a measured or JWST PSF) at the
  acquisition's pixel scale;
- a bare ``float``: a Gaussian width in *grid units* (see :class:`sfw.Grid`).

Pixels are the natural unit for a PSF width (it is what
:func:`estimate_psf_sigma` returns), so prefer the two classes.
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from photutils.detection import DAOStarFinder
from photutils.psf import fit_fwhm
from photutils.utils.exceptions import NoDetectionsWarning
from scipy.spatial import KDTree

from sfw.background import estimate_background

logger = logging.getLogger(__name__)

# Gaussian: FWHM = 2·sqrt(2·ln 2)·σ  ≈ 2.3548·σ
_FWHM_TO_SIGMA = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))


# ── PSF models ───────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class GaussianPSF:
    """Isotropic Gaussian PSF.

    Parameters
    ----------
    sigma_px : float
        Standard deviation in source pixels.
    """

    sigma_px: float

    def __post_init__(self) -> None:
        if not (np.isfinite(self.sigma_px) and self.sigma_px > 0.0):
            raise ValueError(f"sigma_px must be finite and > 0, got {self.sigma_px!r}")


@dataclass(frozen=True, eq=False, init=False)
class KernelPSF:
    """Sampled PSF stamp, convolved with instead of the analytic Gaussian.

    Parameters
    ----------
    stamp : (kh, kw) array
        Non-negative PSF at the acquisition's pixel scale, centred on
        ``(kh // 2, kw // 2)``. It is normalised to unit sum. It may be larger
        than the frames it is applied to: the convolution is linear.
    sigma_px : float, optional
        Effective Gaussian width in source pixels. The solver only uses it to
        merge near-duplicate atoms (within ``sigma / 2``). Fitted from the
        stamp with :func:`fit_gaussian_sigma` when omitted.
    """

    stamp: np.ndarray
    sigma_px: float

    def __init__(self, stamp: np.ndarray, sigma_px: float | None = None) -> None:
        stamp = np.array(stamp, dtype=np.float64, order="C")
        if stamp.ndim != 2:
            raise ValueError(f"stamp must be 2-D, got shape {stamp.shape}")
        if not np.isfinite(stamp).all() or (stamp < 0).any():
            raise ValueError("stamp must be finite and non-negative")
        total = float(stamp.sum())
        if not total > 0.0:
            raise ValueError("stamp must have a positive sum")
        stamp /= total
        stamp.setflags(write=False)
        sigma = fit_gaussian_sigma(stamp) if sigma_px is None else sigma_px
        if not (np.isfinite(sigma) and sigma > 0.0):
            raise ValueError(f"sigma_px must be finite and > 0, got {sigma!r}")
        object.__setattr__(self, "stamp", stamp)
        object.__setattr__(self, "sigma_px", float(sigma))


PSFLike = GaussianPSF | KernelPSF | float
"""What the solver entry points accept as ``psf``; a float is in grid units."""


def fit_gaussian_sigma(psf_image: np.ndarray, *, fit_shape: int | None = None) -> float:
    """Fit a circular Gaussian to a centred PSF stamp; return σ in stamp pixels.

    Uses the same ``photutils`` path as :func:`estimate_psf_sigma`
    (``fit_fwhm`` with a ``CircularGaussianPRF``), centred on the PSF peak.
    """
    img = np.nan_to_num(np.asarray(psf_image, dtype=np.float64))
    if img.ndim != 2:
        raise ValueError("psf_image must be 2-D")

    # Peak pixel as the fit centre (row, col) -> photutils xypos is (x=col, y=row).
    ypos, xpos = (float(v) for v in np.unravel_index(int(np.argmax(img)), img.shape))

    if fit_shape is None:
        side = min(min(img.shape), 21)
        fit_shape = side if side % 2 == 1 else side - 1  # fit_shape must be odd

    fwhm = fit_fwhm(img, xypos=[(xpos, ypos)], fwhm=3.0, fit_shape=fit_shape)
    return float(np.atleast_1d(fwhm)[0]) * _FWHM_TO_SIGMA


# ── estimation from data ─────────────────────────────────────────────────────


def _as_frames(frames) -> Sequence[np.ndarray]:
    """Accept one (Ny, Nx) frame, a (F, Ny, Nx) stack, or a sequence of frames."""
    if isinstance(frames, np.ndarray) and frames.ndim == 2:
        return [frames]
    if isinstance(frames, np.ndarray) and frames.ndim != 3:
        raise ValueError(f"expected a 2-D frame or 3-D stack, got shape {frames.shape}")
    return frames


def estimate_psf_sigma(
    frames: np.ndarray | Sequence[np.ndarray],
    n_frames: int = 20,
    *,
    fwhm_guess_px: float = 3.5,
    n_sigma_threshold: float = 5.0,
    isolation_radius_px: float = 11.0,
    fit_shape: int = 11,
) -> float | None:
    """Estimate PSF σ (in pixels) from isolated single-molecule events.

    Pipeline (all photutils):

    1. Per-frame background subtraction via :func:`sfw.background.estimate_background`.
    2. :class:`photutils.detection.DAOStarFinder` detects bright peaks
       above ``n_sigma_threshold · noise_std``.
    3. A KDTree isolation filter drops any peak that has another
       detection within ``isolation_radius_px``. This matters on HD data,
       where overlapping PSFs would otherwise broaden the fit.
    4. :func:`photutils.psf.fit_fwhm` runs a ``CircularGaussianPRF`` fit
       on each kept peak in a ``fit_shape × fit_shape`` window.
    5. Median of the fitted FWHMs, converted to σ via the Gaussian
       relation.

    Parameters
    ----------
    frames               : a (Ny, Nx) frame, a (F, Ny, Nx) stack, or a
                           sequence of frames (raw or normalised).
    n_frames             : maximum number of frames sampled from the front
                           of the stack.
    fwhm_guess_px        : initial FWHM passed to DAOStarFinder and
                           fit_fwhm. A factor of ~2× off is tolerated.
    n_sigma_threshold    : detection threshold expressed in units of the
                           per-frame background noise σ.
    isolation_radius_px  : minimum allowed distance (px) to the nearest
                           other detection in the same frame.
    fit_shape            : side length (px) of the square fitting window.

    Returns
    -------
    Median estimated σ in pixels, or None if no isolated spots were found.
    """
    frames = _as_frames(frames)
    n = min(n_frames, len(frames))
    fwhms: list[float] = []
    max_sigma_px = 0.5 * fit_shape  # reject implausible fits

    for frame in frames[:n]:
        arr = np.asarray(frame, dtype=np.float64)
        bg = estimate_background(arr)
        sub = arr - bg.level  # no clip: keep the signed residual

        finder = DAOStarFinder(
            threshold=n_sigma_threshold * float(bg.noise_std),
            fwhm=fwhm_guess_px,
            exclude_border=True,
        )
        # An empty field is an expected outcome when estimating the PSF; it
        # should simply contribute no fitted widths, not emit a warning for
        # every sampled frame.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", NoDetectionsWarning)
            sources = finder(sub)
        if sources is None or len(sources) == 0:
            continue

        xy = np.column_stack(
            (np.asarray(sources["x_centroid"]), np.asarray(sources["y_centroid"]))
        )
        tree = KDTree(xy)
        nbrs = tree.query_ball_point(xy, r=isolation_radius_px)
        isolated = [i for i, neigh in enumerate(nbrs) if len(neigh) == 1]
        if not isolated:
            continue

        try:
            fitted = fit_fwhm(
                sub,
                xypos=xy[isolated],
                fwhm=fwhm_guess_px,
                fit_shape=fit_shape,
            )
        except Exception:
            # fit_fwhm raises if astropy's fitter fails to converge on the
            # whole batch; skip the frame rather than the whole stack.
            logger.debug("fit_fwhm failed on a frame", exc_info=True)
            continue

        for f in np.atleast_1d(fitted):
            sigma_est = float(f) * _FWHM_TO_SIGMA
            if 0.3 < sigma_est < max_sigma_px:
                fwhms.append(float(f))

    if not fwhms:
        return None

    return float(np.median(fwhms)) * _FWHM_TO_SIGMA


class SigmaCheck(NamedTuple):
    """Result of :func:`check_sigma`; widths in source pixels."""

    assumed_px: float
    measured_px: float | None
    rel_diff: float | None


def check_sigma(
    psf: GaussianPSF | KernelPSF | float,
    frames: np.ndarray | Sequence[np.ndarray],
    *,
    rtol: float = 0.2,
) -> SigmaCheck:
    """Compare an assumed PSF width with the one measured on the data.

    Emits a ``UserWarning`` when they differ by more than ``rtol`` (relative)
    or when no isolated spot can be measured, and returns both widths.

    Parameters
    ----------
    psf : the assumed PSF; a float is a Gaussian width in source pixels.
    frames : frames to measure on (see :func:`estimate_psf_sigma`).
    rtol : relative mismatch above which a warning is emitted.
    """
    assumed = float(psf) if isinstance(psf, (int, float)) else float(psf.sigma_px)
    measured = estimate_psf_sigma(frames)
    if measured is None:
        warnings.warn(
            "check_sigma: no isolated spots found; cannot verify sigma.",
            UserWarning,
            stacklevel=2,
        )
        return SigmaCheck(assumed, None, None)
    rel = abs(assumed - measured) / measured
    if rel > rtol:
        warnings.warn(
            f"Assumed PSF sigma ({assumed:.2f} px) differs from the one measured "
            f"on the data ({measured:.2f} px) by {rel:.0%}.",
            UserWarning,
            stacklevel=2,
        )
    return SigmaCheck(assumed, measured, rel)
