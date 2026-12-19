"""The forward model is smooth in the atoms' positions, and the NumPy mirror in
``sfw._model`` matches the C++ one.

A model with a kink at pixel centres (bilinear interpolation of the PSF stamp)
stops the joint L-BFGS step there: atoms end on pixel centres and frames end
"stalled" with a certificate above 1.
"""

from __future__ import annotations

import numpy as np
import pytest

import sfw
from sfw import astro
from sfw._model import GaussianModel, SplineModel


def _asymmetric_kernel(n: int = 15) -> np.ndarray:
    t = np.arange(n) - n // 2
    k = np.exp(-(t[:, None] ** 2) / (2 * 1.2**2) - t[None, :] ** 2 / (2 * 2.0**2))
    k *= 1.0 + 0.5 * np.tanh(t[None, :] + 0.5 * t[:, None])
    return k / k.sum()


MODELS = {
    "gaussian": GaussianModel(1.4),
    "spline": SplineModel.from_kernel(_asymmetric_kernel()),
}


@pytest.mark.parametrize("model", MODELS.values(), ids=MODELS.keys())
def test_model_equals_its_stamp_at_integer_positions(model):
    stamp = model.stamp()
    r = stamp.shape[0] // 2
    img = model.render(np.array([1.0]), np.array([[20.0, 20.0]]), (41, 41))
    np.testing.assert_allclose(img[20 - r : 21 + r, 20 - r : 21 + r], stamp, atol=1e-15)


@pytest.mark.parametrize("model", MODELS.values(), ids=MODELS.keys())
def test_flux_does_not_depend_on_the_sub_pixel_position(model):
    totals = [
        model.render(np.array([1.0]), np.array([[30.0 + d, 30.0 - d]]), (61, 61)).sum()
        for d in np.linspace(0.0, 1.0, 11)
    ]
    np.testing.assert_allclose(totals, 1.0, atol=1e-5)


@pytest.mark.parametrize("model", MODELS.values(), ids=MODELS.keys())
def test_data_term_has_no_kink_at_pixel_centres(model):
    """The loss along a path through a pixel centre has a continuous slope."""
    shape = (32, 32)
    y = model.render(np.array([1.0]), np.array([[15.4, 16.3]]), shape)

    def loss(col):
        img = model.render(np.array([1.0]), np.array([[15.4, col]]), shape)
        return 0.5 * np.sum((img - y) ** 2)

    h = 1e-4
    node = 17.0
    left = (loss(node) - loss(node - h)) / h
    right = (loss(node + h) - loss(node)) / h
    # A bilinear model jumps by ~30 % of the slope here (sigma = 1.4 px).
    assert abs(right - left) < 1e-3 * abs(left)


def test_numpy_kernel_model_matches_the_cpp_operator():
    """psf_forward data is fitted exactly by the C++ custom-kernel model."""
    pytest.importorskip("sfw._cpp_sfw")
    ny = nx = 48
    grid = sfw.Grid.unit(nx)
    kernel = _asymmetric_kernel()
    px = np.array([[10.3, 20.7], [30.55, 5.2], [0.4, 46.9]])
    x = grid.from_pixels(px, (ny, nx))
    a = np.array([1.0, 0.6, 1.4])
    img = astro.psf_forward(a, x, ny, nx, kernel, grid=grid)
    opt = sfw.create_amplitude_optimizer(grid, sfw.KernelPSF(kernel, sigma_px=1.6))
    fitted, _ = opt(img, x, 1e-12)
    np.testing.assert_allclose(fitted, a, rtol=1e-6)


@pytest.mark.parametrize("backend", ["cpp", "ceres"])
@pytest.mark.parametrize("psf", ["gaussian", "kernel"])
def test_noiseless_off_grid_sources_are_recovered_exactly(backend, psf):
    """Model, gradient and solver agree: data from the model at sub-pixel
    positions is fitted to 1e-4 px."""
    if backend == "ceres":
        pytest.importorskip("sfw._cpp_sfw_ceres")
    ny = nx = 48
    grid = sfw.Grid.unit(nx)
    px = np.array([[12.37, 30.81], [33.52, 14.16]])
    x = grid.from_pixels(px, (ny, nx))
    a = np.array([1.0, 0.8])
    if psf == "gaussian":
        model = sfw.GaussianPSF(1.4)
        img = astro.gaussian_forward(
            a, x, ny, nx, grid=grid, sigma=grid.sigma_from_px(1.4, nx)
        )
    else:
        kernel = _asymmetric_kernel()
        model = sfw.KernelPSF(kernel, sigma_px=1.6)
        img = astro.psf_forward(a, x, ny, nx, kernel, grid=grid)
    rec = sfw.create_runner(grid, model, backend=backend)(img, 1e-6)
    got = rec.to_pixels()[np.argsort(-rec.a)][:2]
    order = np.argsort(got[:, 0])
    np.testing.assert_allclose(got[order], px, atol=1e-4)
