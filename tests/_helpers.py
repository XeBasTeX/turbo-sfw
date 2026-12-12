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


def gaussian_stack(
    n_frames: int,
    n_spots_per_frame: int,
    sigma_px: float,
    N: int = 128,
    amplitude: float = 100.0,
    noise: float = 1.0,
    margin: float = 10.0,
    seed: int = 0,
) -> list[np.ndarray]:
    """Build a stack of frames containing ``n_spots_per_frame`` Gaussians.

    Spots are placed uniformly inside ``[margin, N-margin]`` per axis. Positions
    and σ are in pixels, unlike ``make_synth_frame`` which works in grid units.
    """
    grid = np.arange(N, dtype=np.float64)
    X, Y = np.meshgrid(grid, grid, indexing="ij")
    rng = np.random.default_rng(seed)
    sig2 = 2.0 * sigma_px * sigma_px
    frames: list[np.ndarray] = []
    for _ in range(n_frames):
        img = np.zeros((N, N), dtype=np.float64)
        for x0, y0 in rng.uniform(margin, N - margin, size=(n_spots_per_frame, 2)):
            img += amplitude * np.exp(-((X - x0) ** 2 + (Y - y0) ** 2) / sig2)
        img += rng.normal(0.0, noise, size=img.shape)
        frames.append(img)
    return frames


PEDESTAL_TRUTH = [[0.25, 0.25], [0.25, 0.75], [0.75, 0.5]]


def pedestal_stack(
    n_frames: int = 4, pedestal: float = 300.0, sigma: float = 0.03
) -> np.ndarray:
    """Camera-like stack: three sources on a constant offset, with read noise."""
    clean = make_synth_frame(PEDESTAL_TRUTH, np.ones(3), sigma=sigma, dtype=np.float64)
    clean = clean / clean.max() * 1000.0
    rng = np.random.default_rng(0)
    return np.stack(
        [
            clean + pedestal + 10.0 * rng.standard_normal(clean.shape)
            for _ in range(n_frames)
        ]
    )
