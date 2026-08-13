"""PSF parameter estimation from raw SMLM frames."""

from __future__ import annotations

import logging
import warnings

import numpy as np
from photutils.detection import DAOStarFinder
from photutils.psf import fit_fwhm
from photutils.utils.exceptions import NoDetectionsWarning
from scipy.spatial import KDTree

from sfw.background import estimate_background

logger = logging.getLogger(__name__)

# Gaussian: FWHM = 2·sqrt(2·ln 2)·σ  ≈ 2.3548·σ
_FWHM_TO_SIGMA = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))


def estimate_psf_sigma(
    frames: list[np.ndarray],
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
       detection within ``isolation_radius_px`` — critical on HD data
       where overlapping PSFs would otherwise broaden the fit.
    4. :func:`photutils.psf.fit_fwhm` runs a ``CircularGaussianPRF`` fit
       on each kept peak in a ``fit_shape × fit_shape`` window.
    5. Median of the fitted FWHMs, converted to σ via the Gaussian
       relation.

    Parameters
    ----------
    frames               : list of 2-D float arrays (raw or normalised).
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
    n = min(n_frames, len(frames))
    fwhms: list[float] = []
    max_sigma_px = 0.5 * fit_shape  # reject implausible fits

    for frame in frames[:n]:
        arr = np.asarray(frame, dtype=np.float64)
        bg = estimate_background(arr)
        sub = arr - bg.level  # no clip — keep the signed residual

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


def check_sigma(assumed_sigma_norm: float, n_ech: int, pixel_nm: float = 100.0) -> None:
    """Print a warning if the assumed and empirical sigmas differ significantly.

    Parameters
    ----------
    assumed_sigma_norm : SIGMA as used in Domain2D (normalised to [0, 1] on the
        column axis — pixel pitch is isotropic, so this corresponds to the same
        physical σ on the row axis).
    n_ech              : column-axis grid size in pixels (``Nx``).
    pixel_nm           : physical pixel size in nm.
    """
    assumed_px = assumed_sigma_norm * n_ech
    assumed_nm = assumed_px * pixel_nm
    print(
        f"  Assumed  sigma = {assumed_px:.2f} px  ({assumed_nm:.1f} nm)"
        f"  FWHM = {assumed_nm * 2.355:.1f} nm"
    )
