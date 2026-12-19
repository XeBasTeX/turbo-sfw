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
    # A uniform frame's level is a median over thousands of pixels, so it is
    # accurate to a small fraction of the per-pixel noise (measured ~1e-5 vs
    # noise 5e-4). Tolerances are relative to the noise, not the level: a fixed
    # 0.01 would accept 100 % error at bg=0.01.

    @pytest.mark.parametrize("bg", [0.01, 0.30])
    @pytest.mark.parametrize(
        "shape",
        [(32, 32), (64, 128), (128, 32), (128, 128)],
        ids=["min_32x32", "wide", "tall", "square"],
    )
    def test_level_tracks_uniform_background(self, shape, bg):
        """Across dynamic range and frame shapes (incl. the 4 px minimum box)."""
        rng = np.random.default_rng(1)
        frame = _make_frame(shape, bg, noise_std=1e-3, rng=rng)
        est = estimate_background(frame)
        assert abs(est.level - bg) < 0.5 * 1e-3, f"bg={bg}: got {est.level:.6f}"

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
        # A plain mean would be pulled up by 10 * 25 * 0.30 / 16384 ≈ 4.6e-3
        # (~10× the noise); require the level to stay within one noise σ.
        assert abs(est.level - bg) < 5e-4, (
            f"Sources not rejected: expected ~{bg}, got {est.level:.6f}"
        )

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
        # The gradient spans 0.02–0.06, so a tolerance of 0.01 would not tell a
        # median from a mean-of-extremes; stay well inside a quarter of the span.
        assert abs(est.level - true_bg_median) < 1e-3, (
            f"Gradient bg: expected ~{true_bg_median:.4f} (spatial median), "
            f"got {est.level:.4f}"
        )
        # The 2-D deterministic surface must track the linear gradient itself,
        # not only its spatial median.
        true_surface = np.outer(grad, np.ones(N, dtype=np.float32))
        rmse_2d = float(np.sqrt(np.mean((est.map - true_surface) ** 2)))
        assert rmse_2d < 5e-4, f"2-D gradient RMSE too large: {rmse_2d:.6f}"

    def test_curved_halo_under_sources(self):
        """2-D surface tracks a smooth halo underneath emitters and stays read-only."""
        rng = np.random.default_rng(7)
        ny, nx = 64, 64
        yy, xx = np.mgrid[:ny, :nx]
        halo = 150.0 + 200.0 * np.exp(
            -((yy - 28.0) ** 2 + (xx - 34.0) ** 2) / (2.0 * 14.0**2)
        )
        spots = np.zeros_like(halo)
        for r, c in [(26.0, 32.0), (30.0, 36.0), (16.0, 18.0), (48.0, 46.0)]:
            spots += 400.0 * np.exp(-((yy - r) ** 2 + (xx - c) ** 2) / (2.0 * 1.5**2))
        frame = halo + spots + rng.normal(0.0, 5.0, size=(ny, nx))

        est = estimate_background(frame, sigma_px=1.5)
        assert est.map.shape == (ny, nx)
        with pytest.raises(ValueError):
            est.map[0, 0] = 0.0
        assert float(np.sqrt(np.mean((est.map - halo) ** 2))) < 8.0
        assert est.noise_std == pytest.approx(5.0, rel=0.25)

    @pytest.mark.parametrize("noise", [5e-4, 1e-3, 1e-2])
    def test_noise_std_matches_true_noise(self, noise):
        """noise_std is the pixel RMS: within 10% of the injected Gaussian σ."""
        rng = np.random.default_rng(0)
        frame = _make_frame((128, 128), bg=0.05, noise_std=noise, rng=rng)
        est = estimate_background(frame)
        assert est.noise_std == pytest.approx(noise, rel=0.10)

    def test_localized_corner_halo_is_removed(self):
        """A halo covering a small part of the frame must not be flattened."""
        rng = np.random.default_rng(0)
        yy, xx = np.mgrid[:256, :256]
        halo = 200.0 + 250.0 * np.exp(-((yy - 50) ** 2 + (xx - 50) ** 2) / (2 * 20**2))
        est = estimate_background(halo + rng.normal(0.0, 6.0, halo.shape))
        assert np.abs(est.map - halo).max() < 15.0

    @pytest.mark.parametrize("kind", ["poisson", "clipped"])
    def test_noise_std_on_frames_tied_at_the_floor(self, kind):
        rng = np.random.default_rng(0)
        if kind == "poisson":
            frame = rng.poisson(0.3, (64, 64)).astype(float)
        else:
            frame = np.maximum(rng.normal(0.0, 5.0, (64, 64)), 0.0)
        est = estimate_background(frame)
        assert est.noise_std == pytest.approx(frame.std(), rel=0.2)
        assert est.level == pytest.approx(frame.mean(), rel=0.3)
