"""Custom-PSF support in the C++ SFW backends (`psf=` in create_runner)."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

import sfw
from sfw import astro

_HAS_CPP = importlib.util.find_spec("sfw._cpp_sfw") is not None
_HAS_CERES = importlib.util.find_spec("sfw._cpp_sfw_ceres") is not None

pytestmark = pytest.mark.skipif(not _HAS_CPP, reason="C++ backend not built")


def _gaussian_kernel(size: int, sigma_px: float) -> np.ndarray:
    c = (size - 1) / 2.0
    yy, xx = np.mgrid[0:size, 0:size]
    k = np.exp(-((yy - c) ** 2 + (xx - c) ** 2) / (2.0 * sigma_px**2))
    return k / k.sum()


def _asym_kernel(size: int = 25) -> np.ndarray:
    """A clearly non-Gaussian, asymmetric PSF: sharp core + offset side lobe."""
    c = (size - 1) / 2.0
    yy, xx = np.mgrid[0:size, 0:size]
    core = np.exp(-((yy - c) ** 2 + (xx - c) ** 2) / (2.0 * 1.8**2))
    lobe = 0.6 * np.exp(-((yy - c) ** 2 + (xx - (c + 4.0)) ** 2) / (2.0 * 1.4**2))
    k = core + lobe
    return k / k.sum()


def _match_rmse(recovered_x, gt_x, Nx):
    """Per-GT nearest-neighbour localisation RMSE, in pixels."""
    if recovered_x.size == 0:
        return np.inf
    errs = []
    for g in gt_x:
        d = np.linalg.norm(recovered_x - g, axis=1).min()
        errs.append(d)
    return float(np.sqrt(np.mean(np.square(errs))) * (Nx - 1))


def test_gaussian_kernel_matches_analytic_gaussian():
    """A sampled Gaussian passed as psf= reproduces the analytic Gaussian path."""
    Ny = Nx = 64
    sigma_px = 2.5
    sigma = sigma_px / Nx
    a = np.array([1.0, 0.8])
    x = np.array([[0.4, 0.45], [0.6, 0.62]])
    img = astro.gaussian_forward(a, x, Ny, Nx, sigma=sigma)

    grid = sfw.Grid.unit(Nx)
    run_g = sfw.create_runner(grid, sigma, backend="cpp", max_spikes=30)
    run_k = sfw.create_runner(
        grid,
        sigma,
        backend="cpp",
        max_spikes=30,
        psf=_gaussian_kernel(25, sigma_px),
    )
    rg = run_g(img, 1e-4)
    rk = run_k(img, 1e-4)

    assert rg.n_spikes == rk.n_spikes >= 2
    xg = np.asarray(rg.x).reshape(-1, 2)
    xk = np.asarray(rk.x).reshape(-1, 2)
    # Same atoms (sort by row then col for a stable pairing).
    og = xg[np.lexsort((xg[:, 1], xg[:, 0]))]
    ok = xk[np.lexsort((xk[:, 1], xk[:, 0]))]
    assert np.max(np.abs(og - ok)) * (Nx - 1) < 0.3  # < 0.3 px


def test_true_psf_beats_gaussian_on_asymmetric_psf():
    """With an asymmetric PSF, psf= localises true positions; Gaussian-σ is biased."""
    Ny = Nx = 96
    kernel = _asym_kernel(25)
    gt = np.array([[0.3, 0.3], [0.5, 0.7], [0.72, 0.42]])
    a = np.array([1.0, 0.9, 0.8])
    img = astro.psf_forward(a, gt, Ny, Nx, kernel)

    sigma = astro.fit_gaussian_sigma(kernel) / Nx
    grid = sfw.Grid.unit(Nx)
    run_g = sfw.create_runner(grid, sigma, backend="cpp", max_spikes=40)
    run_k = sfw.create_runner(grid, sigma, backend="cpp", max_spikes=40, psf=kernel)
    rg = run_g(img, 1e-4)
    rk = run_k(img, 1e-4)

    rmse_g = _match_rmse(np.asarray(rg.x).reshape(-1, 2), gt, Nx)
    rmse_k = _match_rmse(np.asarray(rk.x).reshape(-1, 2), gt, Nx)
    assert rmse_k < 0.5  # true PSF localises to sub-pixel
    assert rmse_k < rmse_g  # and beats the Gaussian approximation


def test_psf_forward_matches_cpp_custom_psf():
    """numpy psf_forward of the C++ custom-PSF result explains the image."""
    Ny = Nx = 64
    kernel = _asym_kernel(21)
    gt = np.array([[0.4, 0.4], [0.6, 0.55]])
    img = astro.psf_forward(np.array([1.0, 0.7]), gt, Ny, Nx, kernel)
    run = sfw.create_runner(
        sfw.Grid.unit(Nx), 0.03, backend="cpp", max_spikes=30, psf=kernel
    )
    res = run(img, 1e-4)
    assert res.n_spikes >= 2
    model = astro.psf_forward(res.a, np.asarray(res.x).reshape(-1, 2), Ny, Nx, kernel)
    rel = np.linalg.norm(img - model) / np.linalg.norm(img)
    assert rel < 0.2


def test_asymmetric_psf_amplitude_uses_true_adjoint():
    """The fixed-position optimum exposes conjugate-adjoint mistakes directly."""
    Ny = Nx = 64
    kernel = _asym_kernel(21)
    x = np.array([[0.45, 0.55]])
    basis = astro.psf_forward(np.array([1.0]), x, Ny, Nx, kernel)
    true_amp = 0.8
    regul = 1e-4
    img = true_amp * basis
    expected = true_amp - regul / float(np.sum(basis**2))

    opt = sfw.create_amplitude_optimizer(
        sfw.Grid.unit(Nx), 0.03, backend="cpp", psf=kernel, lbfgs_maxiter=100
    )
    fitted, _ = opt(img, x, regul)
    assert float(np.asarray(fitted)[0]) == pytest.approx(expected, abs=2e-3)


def test_psf_with_unknown_backend_raises():
    with pytest.raises(ValueError, match="backend"):
        sfw.create_runner(
            sfw.Grid.unit(64), 0.03, backend="jax", psf=_gaussian_kernel(11, 2.0)
        )


@pytest.mark.skipif(not _HAS_CERES, reason="Ceres backend not built")
def test_ceres_custom_psf_runs():
    Ny = Nx = 64
    kernel = _asym_kernel(21)
    gt = np.array([[0.45, 0.45]])
    img = astro.psf_forward(np.array([1.0]), gt, Ny, Nx, kernel)
    run = sfw.create_runner(
        sfw.Grid.unit(Nx), 0.03, backend="ceres", max_spikes=20, psf=kernel
    )
    res = run(img, 1e-4)
    assert res.n_spikes >= 1
    rmse = _match_rmse(np.asarray(res.x).reshape(-1, 2), gt, Nx)
    assert rmse < 0.6
