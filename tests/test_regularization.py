"""Tests for data-driven regularisation selection (:mod:`sfw.regularization`)."""

from __future__ import annotations

import numpy as np
import pytest
from _helpers import PEDESTAL_TRUTH, closest_dist, make_synth_frame, pedestal_stack
from scipy.ndimage import gaussian_filter

import sfw


def _wide_psf_frame(
    *, ny: int = 64, nx: int = 64, sigma_px: float = 3.5, seed: int = 7
) -> tuple[np.ndarray, np.ndarray]:
    """Moderate-SNR wide-PSF frame (~10σ matched-filter sources) where 3·noise_std fails."""
    rng = np.random.default_rng(seed)
    grid = sfw.Grid.unit(nx)
    gt_px = np.array([[18.0, 20.0], [44.0, 18.0], [32.0, 46.0]])
    sigma_grid = grid.sigma_from_px(sigma_px, nx)
    clean = make_synth_frame(
        grid.from_pixels(gt_px, (ny, nx)),
        [1200.0, 1100.0, 1300.0],
        N=nx,
        Ny=ny,
        sigma=sigma_grid,
        dtype=np.float64,
    )
    noisy = 250.0 + clean + rng.normal(0.0, 10.0, size=(ny, nx))
    return noisy, gt_px


# ── Physical & statistical properties ────────────────────────────────────────


def test_certificate_controls_false_alarms_on_empty_noise_frames():
    rng = np.random.default_rng(123)
    psf = sfw.GaussianPSF(1.5)
    grid = sfw.Grid.unit(64)
    runner = sfw.create_runner(grid, psf, max_iter=5)

    frames = 100.0 + rng.normal(0.0, 12.0, size=(80, 64, 64))
    subs = np.empty_like(frames)
    lams = np.empty(len(frames))
    for i, f in enumerate(frames):
        subs[i], lams[i] = sfw.prepare_frame(
            f, regul="certificate", psf=psf, alpha=0.05
        )

    recs = runner.run_batch(subs, lams, n_threads=2)
    false_alarm_rate = float(np.mean([r.n_spikes > 0 for r in recs]))
    assert false_alarm_rate <= 0.12


def test_alpha_monotonically_controls_threshold():
    rng = np.random.default_rng(0)
    frame = rng.normal(0.0, 5.0, size=(64, 64))
    psf = sfw.GaussianPSF(1.5)
    lam_loose = sfw.estimate_lambda(frame, psf, alpha=0.10)
    lam_default = sfw.estimate_lambda(frame, psf, alpha=0.01)
    lam_strict = sfw.estimate_lambda(frame, psf, alpha=1e-4)
    assert lam_loose < lam_default < lam_strict


def test_psf_width_scaling_recovers_wide_psf_sources_missed_by_fixed_scale():
    """3·noise_std ignores ‖h‖₂ ∝ 1/σ_px and misses 10σ wide-PSF sources completely."""
    frame, gt_px = _wide_psf_frame(sigma_px=3.5)
    psf = sfw.GaussianPSF(3.5)
    grid = sfw.Grid.unit(frame.shape[1])
    run = sfw.create_runner(grid, psf, max_iter=20)

    # Narrow vs wide PSF on identical noise: λ scales down with ‖h‖₂.
    lam_narrow = sfw.estimate_lambda(frame, sfw.GaussianPSF(1.0))
    lam_wide = sfw.estimate_lambda(frame, psf)
    assert lam_wide < 0.45 * lam_narrow

    # Fixed 3·noise_std misses every source; automatic λ recovers all three.
    sub_old, lam_old = sfw.prepare_frame(frame, lambda_scale=3.0)
    assert run(sub_old, lam_old).cropped().n_spikes == 0

    for method in ("certificate", "ebic", "cv"):
        sub, lam = sfw.prepare_frame(frame, regul=method, psf=psf)
        rec = run(sub, lam).cropped()
        assert 3 <= rec.n_spikes <= 4, (method, rec.n_spikes)
        px = rec.to_pixels()
        for target in gt_px:
            assert closest_dist(px, target) < 1.5


@pytest.mark.parametrize("method", ["certificate", "ebic", "cv"])
def test_pedestal_invariance_and_scale_equivariance(method):
    frame = pedestal_stack(n_frames=1, pedestal=0.0)[0]
    psf = 0.03

    lam_base = sfw.estimate_lambda(frame, psf, method=method, rng=42)
    lam_pedestal = sfw.estimate_lambda(frame + 750.0, psf, method=method, rng=42)
    lam_scaled = sfw.estimate_lambda(frame * 25.0, psf, method=method, rng=42)

    assert lam_pedestal == pytest.approx(lam_base, rel=2e-2)
    assert lam_scaled == pytest.approx(25.0 * lam_base, rel=3e-2)


def test_correlated_background_increases_lambda_automatically():
    rng = np.random.default_rng(9)
    white = rng.normal(0.0, 10.0, size=(64, 64))
    corr = gaussian_filter(rng.normal(0.0, 1.0, size=(64, 64)), sigma=2.5)
    corr *= 10.0 / float(np.std(corr))  # identical pixel RMS = 10.0!

    psf = sfw.GaussianPSF(1.5)
    lam_white = sfw.estimate_lambda(white, psf)
    lam_corr = sfw.estimate_lambda(corr, psf)
    assert lam_corr > 2.0 * lam_white


def test_deterministic_2d_halo_is_removed_before_lambda_and_solving():
    """A strong 2-D cell halo is removed so auto-λ recovers sources without tiling the halo."""
    from sfw.regularization import _build_psf_model, _forward_frame

    rng = np.random.default_rng(21)
    ny = nx = 64
    yy, xx = np.mgrid[:ny, :nx]
    halo = 200.0 + 250.0 * np.exp(
        -((yy - 30.0) ** 2 + (xx - 32.0) ** 2) / (2.0 * 20.0**2)
    )
    grid = sfw.Grid.unit(nx)
    psf = sfw.GaussianPSF(1.5)
    model, sigma_px = _build_psf_model(psf, grid, nx)
    gt_px = np.array([[18.0, 20.0], [32.0, 34.0], [46.0, 26.0], [24.0, 48.0]])
    clean = _forward_frame(
        np.array([800.0, 900.0, 850.0, 950.0]),
        grid.from_pixels(gt_px, (ny, nx)),
        (ny, nx),
        model,
        sigma_px,
        grid,
    )
    frame = halo + clean + rng.normal(0.0, 6.0, size=(ny, nx))

    # Scalar median subtraction leaves the 250-count halo, saturating max_iter.
    bg = sfw.estimate_background(frame, sigma_px=1.5)
    run = sfw.create_runner(grid, psf, max_iter=30)
    sub, lam = sfw.prepare_frame(frame, regul="ebic", psf=psf)
    assert not run(frame - bg.level, lam).converged

    # 2-D deterministic background subtraction converges and recovers all four sources.
    rec = run(sub, lam).cropped()
    assert rec.converged
    sig = rec.to_pixels()[rec.a > 1e-2 * rec.a.max()]
    assert 4 <= len(sig) <= 5
    for target in gt_px:
        assert closest_dist(sig, target) < 0.6


@pytest.mark.parametrize("stamp_size", [11, 12])
def test_supports_custom_kernel_psf_and_physical_grid(stamp_size):
    """Odd and even KernelPSF stamps and non-unit physical grids match GaussianPSF."""
    rng = np.random.default_rng(5)
    ny, nx = 32, 48
    frame = 50.0 + rng.normal(0.0, 4.0, size=(ny, nx))

    c = stamp_size // 2
    yy, xx = np.mgrid[:stamp_size, :stamp_size]
    stamp = np.exp(-((yy - c) ** 2 + (xx - c) ** 2) / (2.0 * 1.4**2))
    kpsf = sfw.KernelPSF(stamp, sigma_px=1.4)
    gpsf = sfw.GaussianPSF(1.4)

    grid_phys = sfw.Grid(origin=-500.0, pitch=100.0)
    lam_k = sfw.estimate_lambda(frame, kpsf, grid=grid_phys)
    lam_g = sfw.estimate_lambda(frame, gpsf, grid=grid_phys)
    lam_f = sfw.estimate_lambda(frame, grid_phys.sigma_from_px(1.4, nx), grid=grid_phys)

    assert lam_k == pytest.approx(lam_g, rel=0.05)
    assert lam_f == pytest.approx(lam_g, rel=1e-6)


def test_ebic_handles_shot_noise_and_psf_mismatch():
    rng = np.random.default_rng(11)
    ny = nx = 64
    grid = sfw.Grid.unit(nx)
    gt_px = np.array([[16.0, 16.0], [16.0, 48.0], [48.0, 32.0], [32.0, 32.0]])
    clean = make_synth_frame(
        grid.from_pixels(gt_px, (ny, nx)),
        [5000.0, 6000.0, 4500.0, 5500.0],
        N=nx,
        sigma=grid.sigma_from_px(1.65, nx),  # true σ = 1.65 px
        dtype=np.float64,
    )
    shot = rng.normal(0.0, np.sqrt(2.5 * np.maximum(clean, 0.0)))
    frame = 200.0 + clean + shot + rng.normal(0.0, 35.0, size=(ny, nx))

    psf_assumed = sfw.GaussianPSF(1.5)  # 10% narrower assumed PSF
    sub, lam = sfw.prepare_frame(frame, regul="ebic", psf=psf_assumed)
    rec = sfw.create_runner(grid, psf_assumed, max_iter=30)(sub, lam).cropped()
    assert rec.n_spikes == 4
    for target in gt_px:
        assert closest_dist(rec.to_pixels(), target) < 0.5


@pytest.mark.parametrize("method", ["certificate", "ebic", "cv"])
def test_blank_and_noiseless_frames(method):
    psf = sfw.GaussianPSF(1.5)
    grid = sfw.Grid.unit(32)
    run = sfw.create_runner(grid, psf, max_iter=15)

    blank = np.full((32, 32), 100.0)
    lam_blank = sfw.estimate_lambda(blank, psf, method=method)
    assert lam_blank > 0.0
    rec_blank = run(blank - 100.0, lam_blank)
    assert rec_blank.n_spikes == 0
    assert rec_blank.stop_reason == "certificate"

    clean = make_synth_frame(
        [[0.25, 0.25], [0.75, 0.75]],
        [1.0, 1.0],
        N=32,
        sigma=grid.sigma_from_px(1.5, 32),
        dtype=np.float64,
    )
    lam_clean = sfw.estimate_lambda(clean, psf, method=method)
    rec_clean = run(clean, lam_clean).cropped()
    sig = rec_clean.positions[rec_clean.a > 1e-3 * rec_clean.a.max()]
    assert len(sig) == 2
    for target in ([0.25, 0.25], [0.75, 0.75]):
        assert closest_dist(sig, target) < 1e-2


def test_cv_is_deterministic_by_default_and_accepts_rng():
    frame = pedestal_stack(n_frames=1)[0]
    a = sfw.estimate_lambda(frame, 0.03, method="cv")
    b = sfw.estimate_lambda(frame, 0.03, method="cv")
    c = sfw.estimate_lambda(frame, 0.03, method="cv", rng=np.random.default_rng(99))
    assert a == b
    assert c > 0.0


# ── Entry-point integration ──────────────────────────────────────────────────


def test_runner_auto_regul_single_and_batch():
    stack = pedestal_stack(n_frames=2, pedestal=0.0)
    run = sfw.create_runner(sfw.Grid.unit(stack.shape[2]), 0.03, max_iter=15)

    rec_none = run(stack[0])
    rec_cert = run(stack[0], regul="certificate")
    assert np.array_equal(rec_none.positions, rec_cert.positions)
    for target in PEDESTAL_TRUTH:
        assert closest_dist(rec_none.positions, target) < 1.0 / 63

    batch_recs = run.run_batch(stack, reguls="ebic", n_threads=1)
    assert len(batch_recs) == 2
    for rec in batch_recs:
        for target in PEDESTAL_TRUTH:
            assert closest_dist(rec.positions, target) < 1.0 / 63


@pytest.mark.parametrize(
    "kwargs",
    [
        {"lambda_scale": "auto"},
        {"lambda_scale": "certificate"},
        {"regul": "auto"},
        {"regul": "ebic"},
    ],
)
def test_reconstruct_stack_auto_modes_preserve_data_units(kwargs):
    stack = pedestal_stack(n_frames=2)
    base = sfw.reconstruct_stack(stack, 0.03, n_threads=1, **kwargs)
    scaled = sfw.reconstruct_stack(stack * 10.0, 0.03, n_threads=1, **kwargs)
    np.testing.assert_allclose(scaled.reguls, 10.0 * base.reguls, rtol=3e-2)
    for f in range(2):
        for target in PEDESTAL_TRUTH:
            assert closest_dist(base.positions[base.frame_idx == f], target) < 1.0 / 63


def test_estimate_lambda_scale_accepts_2d_3d_and_sequences():
    stack = pedestal_stack(n_frames=3)
    s_3d = sfw.estimate_lambda_scale(stack, 0.03, n_frames=2, method="certificate")
    s_seq = sfw.estimate_lambda_scale(
        list(stack), 0.03, n_frames=2, method="certificate"
    )
    s_2d = sfw.estimate_lambda_scale(stack[0], 0.03, method="certificate")
    assert s_3d == pytest.approx(s_seq)
    assert s_2d > 0.0


def test_astro_run_field_dependent_auto_regul():
    frame, gt_px = _wide_psf_frame(ny=64, nx=64, sigma_px=2.0)
    sub = frame - sfw.estimate_background(frame).level
    res = sfw.astro.run_field_dependent(
        sub,
        sigma_px_fn=lambda _r, _c: 2.0,
        n_patch=(2, 2),
        overlap=10,
        max_iter=15,
    )
    assert len(res.a) >= 3
    # FieldResult.x holds [row, col] full-image pixel coordinates.
    for target in gt_px:
        assert closest_dist(res.x, target) < 1.0


def _spots(positions_px, amplitudes, sigma_px: float = 1.5) -> np.ndarray:
    grid = sfw.Grid.unit(64)
    return make_synth_frame(
        grid.from_pixels(np.asarray(positions_px, dtype=float), (64, 64)),
        amplitudes,
        N=64,
        sigma=grid.sigma_from_px(sigma_px, 64),
        dtype=np.float64,
    )


@pytest.mark.parametrize("batch", [False, True])
def test_auto_regul_does_not_fit_the_camera_pedestal(batch):
    rng = np.random.default_rng(0)
    frame = 500.0 + _spots([[30.0, 30.0]], [4000.0]) + rng.normal(0, 5, (64, 64))
    run = sfw.create_runner(sfw.Grid.unit(64), sfw.GaussianPSF(1.5))
    rec = (run.run_batch(frame[None])[0] if batch else run(frame)).cropped()
    assert rec.n_spikes == 1
    assert closest_dist(rec.to_pixels(), [30.0, 30.0]) < 0.5


@pytest.mark.parametrize("kind", ["poisson", "clipped"])
def test_auto_lambda_on_frames_tied_at_the_floor(kind):
    rng = np.random.default_rng(0)
    spot = _spots([[30.0, 30.0]], [400.0])
    if kind == "poisson":
        frame = rng.poisson(0.3 + spot).astype(float)
    else:
        frame = np.maximum(rng.normal(0.0, 5.0, (64, 64)) + spot, 0.0)
    run = sfw.create_runner(sfw.Grid.unit(64), sfw.GaussianPSF(1.5), max_iter=30)
    rec = run(frame).cropped()
    assert 1 <= rec.n_spikes <= 3
    assert closest_dist(rec.to_pixels(), [30.0, 30.0]) < 1.0


@pytest.mark.parametrize("bright", [3e4, 1e6])
def test_bright_source_does_not_hide_a_faint_one(bright):
    rng = np.random.default_rng(0)
    clean = _spots([[16.0, 16.0], [48.0, 48.0]], [bright, 850.0])  # faint peak ~60
    frame = 500.0 + clean + rng.normal(0.0, 5.0, (64, 64))
    run = sfw.create_runner(sfw.Grid.unit(64), sfw.GaussianPSF(1.5), max_iter=30)
    assert closest_dist(run(frame).to_pixels(), [48.0, 48.0]) < 1.0


@pytest.mark.parametrize("method", ["ebic", "cv"])
def test_float32_runner_supports_solver_sweeps(method):
    run = sfw.create_runner(
        sfw.Grid.unit(64), 0.03, options=sfw.SolverOptions(dtype="float32")
    )
    rec = run(pedestal_stack(n_frames=1)[0], method)
    for target in PEDESTAL_TRUTH:
        assert closest_dist(rec.positions, target) < 1.0 / 63


# ── Validation error paths ───────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"method": "magic"}, "method"),
        ({"alpha": 0.0}, "alpha"),
        ({"alpha": 1.0}, "alpha"),
        ({"alpha": np.nan}, "alpha"),
        ({"n_grid": 1}, "n_grid"),
        ({"noise_std": -0.1}, "noise_std"),
    ],
)
def test_estimate_lambda_rejects_invalid_arguments(kwargs, match):
    with pytest.raises(ValueError, match=match):
        sfw.estimate_lambda(np.zeros((16, 16)), sfw.GaussianPSF(1.5), **kwargs)


def test_estimate_lambda_rejects_bad_frames_and_grid():
    psf = sfw.GaussianPSF(1.5)
    with pytest.raises(ValueError, match="2-D"):
        sfw.estimate_lambda(np.zeros((2, 16, 16)), psf)
    with pytest.raises(ValueError, match=">= 2"):
        sfw.estimate_lambda(np.zeros((1, 16)), psf)
    with pytest.raises(ValueError, match="finite"):
        sfw.estimate_lambda(np.full((16, 16), np.nan), psf)
    with pytest.raises(TypeError, match="Grid"):
        sfw.estimate_lambda(np.zeros((16, 16)), psf, grid="not_a_grid")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="psf is required"):
        sfw.prepare_frame(np.zeros((16, 16)), regul="auto")
    with pytest.raises(ValueError, match="no frames"):
        sfw.estimate_lambda_scale([], psf)


class TestPsfWidthScaling:
    """``lambda_scale`` keeps its false-alarm level across PSF widths."""

    def test_factor_follows_the_psf_norm(self):
        from sfw._lambda import psf_noise_factor

        assert psf_noise_factor(sfw.GaussianPSF(1.5), None, 64) == pytest.approx(1.0)
        # ‖h‖₂ ≈ 1 / (2 √π σ): doubling the width halves the factor.
        assert psf_noise_factor(sfw.GaussianPSF(3.0), None, 64) == pytest.approx(
            0.5, rel=0.02
        )
        assert psf_noise_factor(None, None, 64) == 1.0

    def test_prepare_frame_scales_lambda_with_the_psf(self):
        from sfw._lambda import psf_noise_factor, subtract_background

        frame = pedestal_stack(n_frames=1)[0]
        psf = sfw.GaussianPSF(2.5)
        _, lam = sfw.prepare_frame(frame, 3.0, psf=psf)
        noise = subtract_background(frame, psf, None)[1].noise_std
        expected = 3.0 * noise * psf_noise_factor(psf, None, frame.shape[1])
        assert lam == pytest.approx(expected, rel=1e-12)

    def test_estimated_scale_reproduces_lambda(self):
        """``estimate_lambda_scale`` returns the scale that gives back its λ."""
        frame = pedestal_stack(n_frames=1)[0]
        psf = sfw.GaussianPSF(2.5)
        scale = sfw.estimate_lambda_scale(frame[None], psf, method="certificate")
        lam = sfw.estimate_lambda(frame, psf, method="certificate")
        assert sfw.prepare_frame(frame, scale, psf=psf)[1] == pytest.approx(lam)
