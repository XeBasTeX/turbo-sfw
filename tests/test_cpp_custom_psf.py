"""Custom-PSF support in the C++ SFW backends (`psf=` in create_runner)."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

import sfw
from sfw import astro

_HAS_CPP = importlib.util.find_spec("sfw._cpp_sfw") is not None
_HAS_CERES = importlib.util.find_spec("sfw._cpp_sfw_ceres") is not None

requires_cpp = pytest.mark.skipif(not _HAS_CPP, reason="C++ backend not built")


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


@requires_cpp
def test_gaussian_kernel_matches_analytic_gaussian():
    """A sampled Gaussian passed as psf= reproduces the analytic Gaussian path."""
    Ny = Nx = 64
    sigma_px = 2.5
    sigma = sigma_px / Nx
    a = np.array([1.0, 0.8])
    x = np.array([[0.4, 0.45], [0.6, 0.62]])
    img = astro.gaussian_forward(a, x, Ny, Nx, sigma=sigma)

    grid = sfw.Grid.unit(Nx)
    run_g = sfw.create_runner(grid, sfw.GaussianPSF(sigma_px), max_iter=30)
    run_k = sfw.create_runner(
        grid, sfw.KernelPSF(_gaussian_kernel(25, sigma_px), sigma_px), max_iter=30
    )
    rg = run_g(img, 1e-4)
    rk = run_k(img, 1e-4)

    assert rg.n_spikes == rk.n_spikes >= 2
    xg = rg.positions
    xk = rk.positions
    # Same atoms (sort by row then col for a stable pairing).
    og = xg[np.lexsort((xg[:, 1], xg[:, 0]))]
    ok = xk[np.lexsort((xk[:, 1], xk[:, 0]))]
    assert np.max(np.abs(og - ok)) * (Nx - 1) < 0.3  # < 0.3 px


@requires_cpp
def test_true_psf_beats_gaussian_on_asymmetric_psf():
    """Use the supplied asymmetric PSF without Gaussian-model bias."""
    Ny = Nx = 96
    kernel = _asym_kernel(25)
    gt = np.array([[0.3, 0.3], [0.5, 0.7], [0.72, 0.42]])
    a = np.array([1.0, 0.9, 0.8])
    img = astro.psf_forward(a, gt, Ny, Nx, kernel)

    psf_k = sfw.KernelPSF(kernel)  # sigma_px fitted from the stamp
    grid = sfw.Grid.unit(Nx)
    run_g = sfw.create_runner(grid, sfw.GaussianPSF(psf_k.sigma_px), max_iter=40)
    run_k = sfw.create_runner(grid, psf_k, max_iter=40)
    rg = run_g(img, 1e-4)
    rk = run_k(img, 1e-4)

    rmse_g = _match_rmse(rg.positions, gt, Nx)
    rmse_k = _match_rmse(rk.positions, gt, Nx)
    assert rmse_k < 0.5  # true PSF localises to sub-pixel
    assert rmse_k < rmse_g  # and beats the Gaussian approximation


@requires_cpp
def test_asymmetric_psf_amplitude_uses_true_adjoint():
    """Check the fixed-position solution for an asymmetric PSF.

    For one atom the L1 solution is exactly ``a - regul / ||basis||^2``. Using
    the unflipped PSF as the adjoint would give ``regul / <h, flip(h)>`` instead,
    which differs by ~1e-2 here, so the tolerance can be very tight.
    """
    Ny = Nx = 64
    kernel = _asym_kernel(21)
    x = np.array([[0.45, 0.55]])
    basis = astro.psf_forward(np.array([1.0]), x, Ny, Nx, kernel)
    true_amp = 0.8
    regul = 1e-3
    img = true_amp * basis
    expected = true_amp - regul / float(np.sum(basis**2))

    opt = sfw.create_amplitude_optimizer(
        sfw.Grid.unit(Nx),
        sfw.KernelPSF(kernel, sigma_px=2.0),
        options=sfw.SolverOptions(lbfgs_maxiter=100),
    )
    fitted, _ = opt(img, x, regul)
    assert float(np.asarray(fitted)[0]) == pytest.approx(expected, abs=1e-6)


@requires_cpp
def test_dual_certificate_uses_true_adjoint_for_asymmetric_psf():
    """At the first iteration eta = adj(y) / regul peaks at a * sum(h^2) / regul
    for an atom on a pixel. A convolution in place of the correlation would give
    sum(h * flip(h)), ~15 % lower for this kernel."""
    Ny = Nx = 64
    kernel = _asym_kernel(21)
    amp, regul = 0.8, 1e-4
    on_pixel = np.array([[32 / (Ny - 1), 30 / (Nx - 1)]])
    img = amp * astro.psf_forward(np.array([1.0]), on_pixel, Ny, Nx, kernel)

    run = sfw.create_runner(
        sfw.Grid.unit(Nx), sfw.KernelPSF(kernel, sigma_px=2.0), max_iter=1
    )
    res = run(img, regul)

    assert res.max_eta == pytest.approx(
        amp * float(np.sum(kernel**2)) / regul, rel=1e-6
    )


def test_psf_with_unknown_backend_raises():
    with pytest.raises(ValueError, match="backend"):
        sfw.create_runner(
            sfw.Grid.unit(64),
            sfw.KernelPSF(_gaussian_kernel(11, 2.0), sigma_px=2.0),
            backend="jax",  # ty: ignore[invalid-argument-type]
        )


@pytest.mark.skipif(not (_HAS_CPP and _HAS_CERES), reason="C++ backends not built")
def test_ceres_custom_psf_runs():
    Ny = Nx = 64
    kernel = _asym_kernel(21)
    gt = np.array([[0.45, 0.45]])
    img = astro.psf_forward(np.array([1.0]), gt, Ny, Nx, kernel)
    run = sfw.create_runner(
        sfw.Grid.unit(Nx),
        sfw.KernelPSF(kernel, sigma_px=2.0),
        backend="ceres",
        max_iter=20,
    )
    res = run(img, 1e-4)
    assert res.n_spikes >= 1
    rmse = _match_rmse(res.positions, gt, Nx)
    assert rmse < 0.6


def test_psf_cache_distinguishes_kernels_of_same_shape():
    """Two kernels of one shape must never share a cached PSF spectrum."""
    from sfw import _cpp_sfw

    Ny = Nx = 64
    narrow = _gaussian_kernel(15, 1.0)
    wide = _gaussian_kernel(15, 3.0)
    img = astro.psf_forward(np.array([1.0]), np.array([[0.5, 0.5]]), Ny, Nx, wide)
    x = np.array([[0.5, 0.5]])
    # Same frame and positions; only the kernel differs. Alternate the calls so
    # the second lookup of each kernel is served from the plan cache.
    losses = [
        _cpp_sfw.optimize_amplitudes(img, x, 1e-4, sigma=0.03, psf=k)[1]
        for k in (narrow, wide, narrow, wide)
    ]
    assert losses[0] == pytest.approx(losses[2])
    assert losses[1] == pytest.approx(losses[3])
    assert losses[1] < losses[0]  # the true (wide) kernel fits better


@requires_cpp
def test_stamp_larger_than_the_frame_is_accepted():
    """The convolution is linear, so a stamp may exceed the frame."""
    Ny = Nx = 24
    yy, xx = np.mgrid[-20:21, -20:21]
    stamp = np.exp(-(yy**2 + xx**2) / (2 * 1.5**2))
    frame = astro.psf_forward(np.array([1.0]), np.array([[0.5, 0.4]]), Ny, Nx, stamp)
    run = sfw.create_runner(sfw.Grid.unit(Nx), sfw.KernelPSF(stamp, 1.5), max_iter=10)
    res = run(frame, 1e-5)
    k = int(np.argmax(res.a))
    np.testing.assert_allclose(res.to_pixels()[k], [0.5 * 23, 0.4 * 23], atol=0.05)
