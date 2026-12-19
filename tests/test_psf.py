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
from _helpers import gaussian_stack

from sfw.psf import GaussianPSF, KernelPSF, check_sigma, estimate_psf_sigma


def test_recovers_sigma_dense():
    """High-density scene: estimator should still be within 10%.

    Regression for the doublet-bias problem on EPFL HD-2D — the isolation
    filter should reject overlapping detections so the surviving fits
    measure single-PSF widths.
    """
    sigma_true = 1.3
    frames = gaussian_stack(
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


@pytest.mark.parametrize("sigma_true", [1.0, 1.3, 1.8, 2.5])
def test_recovers_varied_sigmas(sigma_true):
    """Sparse scenes across a realistic σ range for STORM-class optics."""
    frames = gaussian_stack(
        n_frames=4, n_spots_per_frame=15, sigma_px=sigma_true, seed=2
    )
    est = estimate_psf_sigma(frames)
    assert est is not None
    assert abs(est - sigma_true) / sigma_true < 0.10, (est, sigma_true)


def test_check_sigma_warns_on_mismatch():
    frames = gaussian_stack(n_frames=4, n_spots_per_frame=20, sigma_px=1.5)
    with pytest.warns(UserWarning, match="differs"):
        result = check_sigma(GaussianPSF(3.0), frames)
    assert result.assumed_px == 3.0
    assert result.measured_px == pytest.approx(1.5, rel=0.15)
    assert result.rel_diff is not None and result.rel_diff > 0.2


def test_check_sigma_silent_when_consistent(recwarn):
    frames = gaussian_stack(n_frames=4, n_spots_per_frame=20, sigma_px=1.5)
    result = check_sigma(GaussianPSF(1.5), np.stack(frames))
    assert not [w for w in recwarn if issubclass(w.category, UserWarning)]
    assert result.rel_diff is not None and result.rel_diff < 0.2


def test_check_sigma_warns_when_nothing_to_measure():
    with pytest.warns(UserWarning, match="no isolated spots"):
        result = check_sigma(GaussianPSF(1.5), np.zeros((64, 64)))
    assert result.measured_px is None


def test_check_sigma_rejects_a_bare_float():
    with pytest.raises(TypeError, match="GaussianPSF"):
        check_sigma(1.5, np.zeros((64, 64)))  # ty: ignore[invalid-argument-type]


def test_estimate_psf_sigma_accepts_a_single_frame_and_a_stack():
    frames = gaussian_stack(n_frames=2, n_spots_per_frame=20, sigma_px=1.5)
    from_list = estimate_psf_sigma(frames)
    assert estimate_psf_sigma(np.stack(frames)) == pytest.approx(from_list)
    assert estimate_psf_sigma(frames[0]) == pytest.approx(1.5, rel=0.15)


class TestPSFModels:
    def test_gaussian_rejects_non_positive_width(self):
        with pytest.raises(ValueError, match="sigma_px"):
            GaussianPSF(0.0)

    def test_gaussian_rejects_a_missing_width_clearly(self):
        """estimate_psf_sigma returns None on frames without isolated spots."""
        with pytest.raises(TypeError, match="estimate_psf_sigma returns None"):
            GaussianPSF(None)  # ty: ignore[invalid-argument-type]

    @pytest.mark.parametrize("bad", ["1.5", True, np.array([1.5])])
    def test_gaussian_rejects_non_numbers(self, bad):
        with pytest.raises(TypeError, match="real number"):
            GaussianPSF(bad)

    def test_gaussian_stores_a_plain_float(self):
        psf = GaussianPSF(np.float32(1.5))  # ty: ignore[invalid-argument-type]
        assert type(psf.sigma_px) is float
        assert hash(psf) == hash(GaussianPSF(1.5))

    def test_kernel_is_normalised_read_only_and_fitted(self):
        yy, xx = np.mgrid[-7:8, -7:8]
        stamp = 5.0 * np.exp(-(yy**2 + xx**2) / (2 * 1.8**2))
        psf = KernelPSF(stamp)
        assert psf.stamp.sum() == pytest.approx(1.0)
        assert not psf.stamp.flags.writeable
        assert psf.sigma_px == pytest.approx(1.8, rel=0.05)
        assert KernelPSF(stamp, sigma_px=2.0).sigma_px == 2.0

    @pytest.mark.parametrize(
        "stamp",
        [np.ones(5), -np.ones((3, 3)), np.zeros((3, 3)), np.full((3, 3), np.nan)],
    )
    def test_kernel_rejects_invalid_stamps(self, stamp):
        with pytest.raises(ValueError):
            KernelPSF(stamp, sigma_px=1.0)


def test_tolerates_nan_pixels():
    """Masked pixels are filled, and an all-NaN frame is skipped."""
    frames = gaussian_stack(n_frames=4, n_spots_per_frame=15, sigma_px=1.5, seed=3)
    frames[0][0, 0] = np.nan
    frames.append(np.full_like(frames[0], np.nan))
    est = estimate_psf_sigma(frames)
    assert est == pytest.approx(1.5, rel=0.1)
