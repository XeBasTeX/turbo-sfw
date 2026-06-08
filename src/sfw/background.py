# -*- coding: utf-8 -*-
"""Background estimation utilities for SMLM frames."""

from typing import NamedTuple

import numpy as np
from photutils.background import Background2D, MedianBackground


class BackgroundEstimate(NamedTuple):
    level: float
    noise_std: float


def estimate_background(frame: np.ndarray) -> BackgroundEstimate:
    """Return a robust background level and noise std for a 2-D frame.

    Uses photutils Background2D with a sigma-clipped median estimator so that
    bright emitters are automatically rejected.  The box size is 1/8 of each
    image dimension (at least 4 px) to capture any large-scale gradient.

    Returns
    -------
    BackgroundEstimate
        .level     — median background intensity (use for subtraction)
        .noise_std — median RMS of the background (use for adaptive λ)
    """
    box = (max(frame.shape[0] // 8, 4), max(frame.shape[1] // 8, 4))
    bkg = Background2D(frame, box_size=box, bkg_estimator=MedianBackground())
    return BackgroundEstimate(
        level=float(bkg.background_median),
        noise_std=float(bkg.background_rms_median),
    )
