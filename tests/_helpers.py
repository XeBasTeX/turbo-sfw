"""Shared fixtures and helpers for the SFW test suite.

All synthetic frames are rendered with the pure-numpy scatter+FFT forward model
(``sfw.astro.gaussian_forward``), which matches the C++ backend's forward
operator exactly, so reconstructions are checked against the same ground truth.
"""

from __future__ import annotations

import numpy as np


# Default domain used across the suite. Backends that need different N or
# sigma can pass overrides — keeping the defaults aligned keeps test data
# interchangeable.
N_ECH = 64
GAUCHE = 0.0
DROIT = 1.0
SIGMA = 0.05
TOL_POS = 3.0 / N_ECH  # 3-pixel tolerance in normalised coords


def make_synth_frame(
    positions,
    amplitudes,
    *,
    N: int = N_ECH,
    Ny: int | None = None,
    sigma: float = SIGMA,
    gauche: float = GAUCHE,
    droit: float = DROIT,
    noise: float = 0.0,
    seed: int = 0,
    dtype=np.float32,
) -> np.ndarray:
    """Synthetic SMLM frame from a discrete measure.

    Uses the pure-numpy scatter+FFT forward model (``astro.gaussian_forward``),
    which matches the C++ backend exactly. ``N`` sets the column (x) axis size;
    ``Ny`` defaults to ``N`` for backwards-compatible square frames, but can
    differ to exercise the rectangular code paths. ``noise > 0`` adds zero-mean
    Gaussian noise from a seeded ``np.random.default_rng``.
    """
    from sfw.astro import gaussian_forward

    Nx = int(N)
    Ny_eff = Nx if Ny is None else int(Ny)
    a = np.asarray(amplitudes, dtype=np.float64)
    x = np.asarray(positions, dtype=np.float64).reshape(-1, 2)
    img = gaussian_forward(
        a, x, Ny_eff, Nx, gauche=gauche, droit=droit, sigma=sigma
    ).astype(dtype)
    if noise > 0.0:
        rng = np.random.default_rng(seed)
        img = img + (noise * rng.standard_normal(img.shape)).astype(dtype)
    return img


def closest_dist(rec_x: np.ndarray, true_pos) -> float:
    """Minimum Euclidean distance from any recovered position to ``true_pos``."""
    rec_x = np.asarray(rec_x).reshape(-1, 2)
    if rec_x.size == 0:
        return float("inf")
    return float(np.linalg.norm(rec_x - np.asarray(true_pos), axis=1).min())
