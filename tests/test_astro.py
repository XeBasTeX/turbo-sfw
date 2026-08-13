"""Tests for sfw.astro — FITS I/O, Gaussian-σ fitting, forward/certificate."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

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


def test_gaussian_forward_matches_cpp_backend():
    """numpy forward op should match the C++ run's own model on its output."""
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

    run = sfw.create_runner(sfw.Grid.unit(Nx), sigma, backend="cpp", max_spikes=20)
    res = run(img.astype(np.float64), 1e-5)
    assert res.n_spikes >= 1
    # The numpy forward of the C++ result should explain most of the image.
    model = astro.gaussian_forward(res.a, res.x, Ny, Nx, sigma=sigma)
    rel = np.linalg.norm(img - model) / np.linalg.norm(img)
    assert rel < 0.3


def test_dual_certificate_shape_and_scale():
    Ny = Nx = 32
    sigma = 0.04
    a = np.array([1.0])
    x = np.array([[0.5, 0.5]])
    img = astro.gaussian_forward(a, x, Ny, Nx, sigma=sigma)
    eta = astro.dual_certificate(img, a, x, sigma=sigma, regul=1e-2)
    assert eta.shape == (Ny, Nx)
    # Residual is ~0 at the exact solution, so |η| should be tiny.
    assert np.abs(eta).max() < 0.5


def test_run_field_dependent_tiling_and_sigma_assignment():
    """Patch-by-patch run: global-coord remap, halo keep-filter, per-patch σ.

    Verifies the plumbing ``run_field_dependent`` owns (tiling, σ-per-patch
    assignment, coordinate remap, core-only keep-filter) — not the C++
    reconstruction quality, which is exercised by the global-run tests above.
    The σ is made to vary by image half so an atom's σ is pinned to where it
    lands, giving a strong remap↔σ coupling check.
    """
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
        img, sigma_px_fn, regul=1e-3, n_patch=(2, 2), max_spikes=20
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


def test_field_model_groups_by_sigma():
    Ny = Nx = 48
    fr = astro.FieldResult(
        a=np.array([1.0, 0.5]),
        x=np.array([[12.0, 12.0], [36.0, 36.0]]),
        n_spikes=2,
        sigma_px=np.array([1.5, 2.5]),
    )
    model = astro.field_model(fr, Ny, Nx)
    assert model.shape == (Ny, Nx)
    assert np.all(np.isfinite(model))
    assert model.max() > 0.0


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
    psf = astro.jwst_psf_stpsf("F444W", fov_pixels=31, oversample=2)
    assert psf.ndim == 2
    assert psf.sum() == pytest.approx(1.0, rel=1e-3)
    assert astro.fit_gaussian_sigma(psf) > 0.0
