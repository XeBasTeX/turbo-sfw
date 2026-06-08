"""Regression tests for ``sfw.psf.estimate_psf_sigma``.

The previous second-moment implementation overestimated σ by ~1.8× on the
bundled EPFL HD-2D dataset because (a) it clipped negative noise, (b) had
no isolation filter, and (c) used a moment estimator that's sensitive to
overlapping PSFs. The new estimator (DAOStarFinder + isolation + photutils
``fit_fwhm``) should recover σ to within a few percent on synthetic
ground truth in both sparse and dense regimes.
"""

from __future__ import annotations

import numpy as np
import pytest

from sfw.psf import check_sigma, estimate_psf_sigma


def _gaussian_stack(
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

    Spots are placed uniformly inside ``[margin, N-margin]`` per axis. This
    is the same generator pattern used in ``tests/test_napari_widget.py``.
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


def test_recovers_sigma_sparse():
    """Sparse scene: estimator should be within 5% of ground truth."""
    sigma_true = 1.3
    frames = _gaussian_stack(
        n_frames=5, n_spots_per_frame=20, sigma_px=sigma_true, seed=0
    )
    est = estimate_psf_sigma(frames)
    assert est is not None
    assert abs(est - sigma_true) / sigma_true < 0.05, (est, sigma_true)


def test_recovers_sigma_dense():
    """High-density scene: estimator should still be within 10%.

    Regression for the doublet-bias problem on EPFL HD-2D — the isolation
    filter should reject overlapping detections so the surviving fits
    measure single-PSF widths.
    """
    sigma_true = 1.3
    frames = _gaussian_stack(
        n_frames=8, n_spots_per_frame=80, sigma_px=sigma_true, seed=1
    )
    est = estimate_psf_sigma(frames)
    assert est is not None
    assert abs(est - sigma_true) / sigma_true < 0.10, (est, sigma_true)


def test_returns_none_on_empty_field():
    """Pure-noise frames must yield None rather than a spurious σ."""
    rng = np.random.default_rng(42)
    frames = [rng.normal(0.0, 1.0, size=(64, 64)) for _ in range(3)]
    assert estimate_psf_sigma(frames) is None


@pytest.mark.parametrize("sigma_true", [1.0, 1.8, 2.5])
def test_recovers_varied_sigmas(sigma_true):
    """Sanity check across a realistic σ range for STORM-class optics."""
    frames = _gaussian_stack(
        n_frames=4, n_spots_per_frame=15, sigma_px=sigma_true, seed=2
    )
    est = estimate_psf_sigma(frames)
    assert est is not None
    assert abs(est - sigma_true) / sigma_true < 0.10, (est, sigma_true)


def test_check_sigma_prints_assumed(capsys):
    """check_sigma prints the assumed σ in both px and nm; verify the line is emitted."""
    check_sigma(0.02, n_ech=128, pixel_nm=100.0)
    out = capsys.readouterr().out
    # 0.02 * 128 = 2.56 px; 2.56 * 100 = 256 nm
    assert "Assumed" in out
    assert "2.56" in out
    assert "256" in out
