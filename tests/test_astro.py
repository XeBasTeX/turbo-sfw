"""Tests for FITS I/O, PSF fitting, and forward models in ``sfw.astro``."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

import sfw
from sfw import astro

_HAS_STPSF = importlib.util.find_spec("stpsf") is not None


def _gaussian_stamp(size: int, sigma_px: float) -> np.ndarray:
    c = (size - 1) / 2.0
    yy, xx = np.mgrid[0:size, 0:size]
    return np.exp(-((yy - c) ** 2 + (xx - c) ** 2) / (2.0 * sigma_px**2))


def test_fit_gaussian_sigma_recovers_known_sigma():
    sigma_true = 2.4
    stamp = _gaussian_stamp(41, sigma_true)
    sigma_fit = astro.fit_gaussian_sigma(stamp)
    assert abs(sigma_fit - sigma_true) / sigma_true < 0.05


def test_sigma_px_to_norm():
    with pytest.warns(DeprecationWarning, match="GaussianPSF"):
        assert astro.sigma_px_to_norm(5.0, 100) == pytest.approx(0.05)


def test_load_fits_image_roundtrip(tmp_path):
    from astropy.io import fits

    data = np.random.default_rng(0).random((20, 16)).astype(np.float32)
    path = tmp_path / "tiny.fits"
    fits.PrimaryHDU(data).writeto(path)

    loaded = astro.load_fits_image(path, normalize=False)
    assert loaded.shape == (20, 16)
    assert loaded.dtype == np.float64
    np.testing.assert_allclose(loaded, data, rtol=1e-6)

    norm = astro.load_fits_image(path, normalize=True)
    assert norm.max() == pytest.approx(1.0)


def test_jwst_psf_from_fits_normalised(tmp_path):
    from astropy.io import fits

    psf = _gaussian_stamp(31, 2.0).astype(np.float32)
    path = tmp_path / "psf.fits"
    fits.PrimaryHDU(psf).writeto(path)
    loaded = astro.jwst_psf_from_fits(path)
    assert loaded.sum() == pytest.approx(1.0, rel=1e-6)


def test_cpp_solution_round_trips_through_numpy_forward_model():
    """Solve a noisy numpy-rendered frame with the C++ backend, then check both
    the atoms and that the numpy forward model of the result explains the image.

    A tiny regularisation lets the solver add many ~1e-3 amplitude atoms fitting
    noise, so the truth is checked via the *dominant* atoms only.
    """
    cpp = importlib.util.find_spec("sfw._cpp_sfw")
    if cpp is None:
        pytest.skip("C++ backend not built")

    import sfw

    Ny = Nx = 64
    sigma = 0.03
    rng = np.random.default_rng(1)
    a = np.array([1.0, 0.7])
    x = np.array([[0.4, 0.55], [0.6, 0.3]])
    img = astro.gaussian_forward(a, x, Ny, Nx, sigma=sigma)
    # Noise must stay small vs the (low) pixel amplitudes the normalised-PSF
    # forward produces (peak ~0.04 here), else it dominates the relative error.
    img = img + 1e-4 * rng.standard_normal((Ny, Nx))

    run = sfw.create_runner(sfw.Grid.unit(Nx), sigma, max_iter=20)
    res = run(img.astype(np.float64), 1e-5)

    rec_a = np.asarray(res.a)
    rec_x = res.positions
    strong = rec_a > 0.1
    assert strong.sum() == 2
    for truth_a, truth_x in zip(a, x, strict=True):
        k = np.linalg.norm(rec_x[strong] - truth_x, axis=1).argmin()
        assert np.linalg.norm(rec_x[strong][k] - truth_x) < 0.5 / (Nx - 1)
        assert rec_a[strong][k] == pytest.approx(truth_a, abs=0.02)

    # Measured ~0.04; leave headroom for platform float differences.
    model = astro.gaussian_forward(res.a, res.positions, Ny, Nx, sigma=sigma)
    rel = np.linalg.norm(img - model) / np.linalg.norm(img)
    assert rel < 0.1


def test_dual_certificate_vanishes_at_the_exact_solution():
    Ny = Nx = 32
    sigma = 0.04
    a = np.array([1.0])
    x = np.array([[0.5, 0.5]])
    img = astro.gaussian_forward(a, x, Ny, Nx, sigma=sigma)
    eta = astro.dual_certificate(img, a, x, sigma=sigma, regul=1e-2)
    assert eta.shape == (Ny, Nx)
    # The residual is exactly zero here, so any non-zero η is a bug.
    assert np.abs(eta).max() < 1e-10


def test_dual_certificate_peaks_at_the_missing_source_and_scales_with_regul():
    """With an empty measure η = Φ*y / λ: argmax at the source, ∝ 1/λ, and a
    negative source gives a negative peak."""
    Ny = Nx = 32
    sigma = 0.04
    empty_a, empty_x = np.zeros(0), np.zeros((0, 2))
    img = astro.gaussian_forward(
        np.array([1.0]), np.array([[0.5, 0.5]]), Ny, Nx, sigma=sigma
    )
    eta = astro.dual_certificate(img, empty_a, empty_x, sigma=sigma, regul=1e-2)
    peak = np.unravel_index(np.argmax(eta), eta.shape)
    # The source sits between pixels 15 and 16 (0.5 * 31 = 15.5).
    assert all(abs(p - 15.5) <= 0.5 for p in peak)

    eta_double_regul = astro.dual_certificate(
        img, empty_a, empty_x, sigma=sigma, regul=2e-2
    )
    np.testing.assert_allclose(eta_double_regul, eta / 2.0)

    eta_neg = astro.dual_certificate(-img, empty_a, empty_x, sigma=sigma, regul=1e-2)
    np.testing.assert_allclose(eta_neg, -eta)
    assert eta_neg.min() == pytest.approx(-eta.max())


def test_run_field_dependent_tiling_and_sigma_assignment():
    """Check tiling, coordinate conversion, and per-patch sigma values."""
    cpp = importlib.util.find_spec("sfw._cpp_sfw")
    if cpp is None:
        pytest.skip("C++ backend not built")

    Ny = Nx = 64
    centers = np.array([[16.0, 16.0], [16.0, 48.0], [48.0, 16.0], [48.0, 48.0]])
    img = astro.gaussian_forward(
        np.array([1.0, 0.9, 0.8, 0.7]),
        centers,
        Ny,
        Nx,
        gauche=0.0,
        droit=float(Nx),
        sigma=1.5,
    )

    # σ depends only on the row: top half -> 1.0, bottom half -> 2.0. With a 2x2
    # tiling the patch centres are at rows 16 (top) and 48 (bottom).
    def sigma_px_fn(row, col):
        return 1.0 if row < 32 else 2.0

    fr = astro.run_field_dependent(
        img, sigma_px_fn, regul=1e-3, n_patch=(2, 2), max_iter=20
    )

    assert fr.n_spikes >= 1
    # Output arrays are mutually aligned.
    assert fr.a.shape == (fr.n_spikes,)
    assert fr.x.shape == (fr.n_spikes, 2)
    assert fr.sigma_px.shape == (fr.n_spikes,)
    # Every position was remapped into the full image (global pixel coords).
    assert np.all(fr.x[:, 0] >= 0) and np.all(fr.x[:, 0] < Ny)
    assert np.all(fr.x[:, 1] >= 0) and np.all(fr.x[:, 1] < Nx)
    # 2x2 tiling -> 4 patches, two distinct σ (top row 1.0, bottom row 2.0).
    assert len(fr.patch_sigmas) == 4
    assert sorted(set(fr.patch_sigmas)) == [1.0, 2.0]
    # Remap↔σ coupling: an atom kept in a top-half core carries the top σ, and a
    # bottom-half atom the bottom σ (the keep-filter assigns each to one patch).
    top = fr.x[:, 0] < 32
    assert np.all(fr.sigma_px[top] == 1.0)
    assert np.all(fr.sigma_px[~top] == 2.0)


def test_run_field_dependent_with_psf_tracks_patch_kernels(monkeypatch):
    """The PSF path keeps each result associated with its patch kernel."""
    import sfw

    def fake_create_runner(grid, psf, **_kwargs):
        assert isinstance(psf, sfw.KernelPSF)

        def run(acquisition, _regul):
            ny, nx = acquisition.shape
            centre_px = np.array([[0.5 * ny, 0.5 * nx]])
            return sfw.Reconstruction(
                a=np.array([1.0]),
                positions=grid.from_pixels(centre_px, (ny, nx)),
                grid=grid,
                shape=(ny, nx),
                stop_reason="stalled",
            )

        return run

    def psf_fn(row, col):
        kernel = _gaussian_stamp(9, 1.0 + (row + col) / 128.0)
        return kernel / kernel.sum()

    monkeypatch.setattr(sfw, "create_runner", fake_create_runner)
    result = astro.run_field_dependent(
        np.zeros((64, 64)),
        psf_fn=psf_fn,
        regul=1e-3,
        n_patch=(2, 2),
        overlap=0,
    )

    assert result.n_spikes == 4
    np.testing.assert_array_equal(result.patch_index, np.arange(4))
    assert len(result.patch_kernels) == 4
    assert all(kernel.shape == (9, 9) for kernel in result.patch_kernels)

    model = astro.field_model_psf(result, 64, 64)
    assert model.shape == (64, 64)
    assert np.all(np.isfinite(model))
    assert model.sum() == pytest.approx(4.0)


def test_field_model_groups_by_sigma():
    """Each atom is rendered with its own σ: mass is Σa, and the pixel under an
    isolated atom has the analytic peak a / (2πσ²)."""
    Ny = Nx = 48
    fr = astro.FieldResult(
        a=np.array([1.0, 0.5]),
        x=np.array([[12.0, 12.0], [36.0, 36.0]]),
        n_spikes=2,
        sigma_px=np.array([1.5, 2.5]),
    )
    model = astro.field_model(fr, Ny, Nx)
    assert model.shape == (Ny, Nx)
    # Linear convolution: the far tail past the frame edge (the σ = 2.5 atom is
    # 4.4σ from it) is lost rather than wrapped back in.
    assert model.sum() == pytest.approx(1.5, rel=1e-5)
    assert model[12, 12] == pytest.approx(1.0 / (2 * np.pi * 1.5**2), rel=1e-2)
    assert model[36, 36] == pytest.approx(0.5 / (2 * np.pi * 2.5**2), rel=1e-2)
    # Swapping the σ assignment changes the peaks, so σ really is per-atom.
    swapped = astro.FieldResult(
        a=fr.a, x=fr.x, n_spikes=2, sigma_px=np.array([2.5, 1.5])
    )
    assert astro.field_model(swapped, Ny, Nx)[12, 12] < model[12, 12]


def test_sigma_map_at_returns_scalar():
    from scipy.interpolate import RegularGridInterpolator

    rows = np.array([0.0, 10.0])
    cols = np.array([0.0, 10.0])
    grid = np.array([[1.0, 2.0], [3.0, 4.0]])
    interp = RegularGridInterpolator(
        (rows, cols), grid, bounds_error=False, fill_value=None
    )
    sm = astro.SigmaMap(interp=interp, sigma_grid=grid, rows=rows, cols=cols)
    val = sm.at(5.0, 5.0)
    assert isinstance(val, float)
    assert val == pytest.approx(2.5)  # bilinear centre of [[1,2],[3,4]]


def test_field_model_empty_is_zero():
    empty = astro.FieldResult(a=np.zeros((0,)), x=np.zeros((0, 2)), n_spikes=0)
    model = astro.field_model(empty, 16, 16)
    assert model.shape == (16, 16)
    assert not np.any(model)


def test_field_dependent_rejects_odd_image_dimensions():
    with pytest.raises(ValueError, match="even Ny and Nx"):
        astro.run_field_dependent(
            np.zeros((63, 64)), lambda _row, _col: 1.5, regul=1e-3
        )


def test_prepare_psf_kernel_even_limit_fits_inside_patch():
    kernel = _gaussian_stamp(21, 2.0)
    cropped = astro.prepare_psf_kernel(kernel, size=10)
    assert cropped.shape == (9, 9)
    assert cropped.sum() == pytest.approx(1.0)


@pytest.mark.slow
@pytest.mark.skipif(not _HAS_STPSF, reason="stpsf not installed")
def test_jwst_psf_stpsf_runs():
    try:
        psf = astro.jwst_psf_stpsf("F444W", fov_pixels=31, oversample=2)
    except OSError as exc:  # stpsf raises OSError when its data files are absent
        if "STPSF" not in str(exc):
            raise
        pytest.skip(f"STPSF reference data not installed: {exc}".splitlines()[0])
    assert psf.ndim == 2
    assert psf.sum() == pytest.approx(1.0, rel=1e-3)
    assert astro.fit_gaussian_sigma(psf) > 0.0


@pytest.mark.parametrize("shape", [(64, 64), (48, 80)])
def test_numpy_forward_model_matches_the_cpp_operator(shape):
    """gaussian_forward mirrors the C++ phi_fwd, edges and margin included."""
    cpp = pytest.importorskip("sfw._cpp_sfw")
    Ny, Nx = shape
    grid = sfw.Grid.unit(Nx)
    sigma = grid.sigma_from_px(1.6, Nx)
    px = np.array([[10.3, 0.2], [Ny - 1.0, 40.7], [20.5, Nx - 0.6], [-1.5, 12.0]])
    x = grid.from_pixels(px, (Ny, Nx))
    a = np.array([1.0, 0.7, 1.3, 0.9])
    want = cpp.render(a, x, Ny, Nx, *grid.bounds(Nx), sigma=sigma)
    got = astro.gaussian_forward(a, x, Ny, Nx, grid=grid, sigma=sigma)
    np.testing.assert_allclose(got, want, atol=1e-12)
    # Linear, not circular: nothing wraps from the last column onto the first.
    lone = astro.gaussian_forward(a[2:3], x[2:3], Ny, Nx, grid=grid, sigma=sigma)
    assert lone[:, :3].max() < 1e-12 * lone.max()
