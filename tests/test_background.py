"""
Tests for background estimation (sfw.background.estimate_background).
"""

import numpy as np
import pytest
from sfw.background import estimate_background


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_frame(shape, bg, noise_std, rng):
    frame = np.full(shape, bg, dtype=np.float32)
    frame += rng.normal(0, noise_std, shape).astype(np.float32)
    return frame


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestEstimateBackground:
    def test_uniform_frame(self):
        """Pure uniform background — estimate must be very close to truth."""
        rng = np.random.default_rng(0)
        bg = 0.05
        frame = _make_frame((128, 128), bg, noise_std=5e-4, rng=rng)
        est = estimate_background(frame)
        assert abs(est.level - bg) < 0.005, f"Expected ~{bg}, got {est.level:.4f}"

    @pytest.mark.parametrize("bg", [0.01, 0.05, 0.15, 0.30])
    def test_various_background_levels(self, bg):
        """Estimator should track background across the full dynamic range."""
        rng = np.random.default_rng(1)
        frame = _make_frame((128, 128), bg, noise_std=1e-3, rng=rng)
        est = estimate_background(frame)
        assert abs(est.level - bg) < 0.01, (
            f"bg={bg}: expected ~{bg}, got {est.level:.4f}"
        )

    def test_bright_sources_ignored(self):
        """Sigma-clipped estimator must reject bright emitters."""
        rng = np.random.default_rng(42)
        bg = 0.03
        frame = _make_frame((128, 128), bg, noise_std=5e-4, rng=rng)
        # Scatter 10 bright point sources (10× the background level)
        for r, c in [
            (20, 20),
            (60, 40),
            (100, 80),
            (30, 110),
            (90, 90),
            (10, 70),
            (50, 55),
            (80, 15),
            (115, 100),
            (40, 90),
        ]:
            frame[r - 2 : r + 3, c - 2 : c + 3] += 0.30
        est = estimate_background(frame)
        assert abs(est.level - bg) < 0.01, (
            f"Sources not rejected: expected ~{bg}, got {est.level:.4f}"
        )

    def test_returns_named_tuple(self):
        """Return value must be a BackgroundEstimate with float fields."""
        frame = np.ones((64, 64), dtype=np.float32) * 0.1
        est = estimate_background(frame)
        assert isinstance(est.level, float)
        assert isinstance(est.noise_std, float)

    def test_noise_std_positive(self):
        """noise_std must be strictly positive."""
        rng = np.random.default_rng(5)
        frame = _make_frame((64, 64), bg=0.05, noise_std=1e-3, rng=rng)
        est = estimate_background(frame)
        assert est.noise_std > 0

    def test_noise_std_tracks_noise(self):
        """noise_std should be larger for noisier frames."""
        rng = np.random.default_rng(6)
        frame_low = _make_frame((128, 128), bg=0.05, noise_std=1e-3, rng=rng)
        frame_high = _make_frame((128, 128), bg=0.05, noise_std=1e-2, rng=rng)
        est_low = estimate_background(frame_low)
        est_high = estimate_background(frame_high)
        assert est_high.noise_std > est_low.noise_std

    def test_non_square_frame(self):
        """Estimator must handle non-square inputs without error."""
        rng = np.random.default_rng(7)
        bg = 0.04
        frame = _make_frame((64, 128), bg, noise_std=5e-4, rng=rng)
        est = estimate_background(frame)
        assert abs(est.level - bg) < 0.01

    def test_gradient_background(self):
        """Slowly varying background — median over boxes should stay close to
        the spatial median of the frame."""
        rng = np.random.default_rng(3)
        N = 128
        # Linear gradient from 0.02 to 0.06 across the frame
        grad = np.linspace(0.02, 0.06, N, dtype=np.float32)
        frame = np.outer(grad, np.ones(N, dtype=np.float32))
        frame += rng.normal(0, 5e-4, frame.shape).astype(np.float32)
        est = estimate_background(frame)
        # The true background median is the spatial median of the gradient (0.04)
        true_bg_median = 0.04
        assert abs(est.level - true_bg_median) < 0.01, (
            f"Gradient bg: expected ~{true_bg_median:.4f} (spatial median), got {est.level:.4f}"
        )

    def test_small_frame(self):
        """Minimum viable frame — box_size falls back to 4 px, no crash."""
        rng = np.random.default_rng(9)
        bg = 0.05
        # 32×32: box = max(32//8, 4) = 4
        frame = _make_frame((32, 32), bg, noise_std=1e-3, rng=rng)
        est = estimate_background(frame)
        assert abs(est.level - bg) < 0.02, (
            f"Small frame: expected ~{bg}, got {est.level:.4f}"
        )

    def test_box_size_uses_both_dimensions(self):
        """For a tall narrow frame, box_size must respect the column dimension."""
        rng = np.random.default_rng(11)
        bg = 0.06
        # 128 rows × 32 cols: box should be (16, 4) not (16, 16)
        frame = _make_frame((128, 32), bg, noise_std=5e-4, rng=rng)
        # If box_size were (16, 16) this would raise; (16, 4) should be fine
        est = estimate_background(frame)
        assert abs(est.level - bg) < 0.01
