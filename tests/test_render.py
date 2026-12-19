"""Tests for ``sfw.render``: pure-NumPy rasterisation and the matplotlib overlay."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # headless backend for plot_overlay tests

import matplotlib.pyplot as plt
import numpy as np
import pytest

import sfw
from sfw import Grid
from sfw.render import gaussian_image, plot_overlay, save_super_resolved, splat


def _measure(a, positions, shape, grid=None) -> sfw.Reconstruction:
    """A reconstruction holding ``a`` at ``[y, x]`` ``positions``."""
    return sfw.Reconstruction(
        a=np.asarray(a, dtype=np.float64),
        positions=np.asarray(positions, dtype=np.float64).reshape(-1, 2),
        grid=Grid.unit(shape[1]) if grid is None else grid,
        shape=shape,
        stop_reason="certificate",
    )


def _rec(shape=(24, 40)) -> sfw.Reconstruction:
    grid = Grid.unit(shape[1])
    px = np.array([[5.0, 7.25], [12.5, 30.0], [0.0, 39.0]])
    return _measure([1.0, 2.0, 0.5], grid.from_pixels(px, shape), shape, grid)


# ── gaussian_image ──────────────────────────────────────────────────────────


def test_empty_measure_returns_zeros():
    img = gaussian_image(_measure([], np.zeros((0, 2)), (32, 32)), sigma_px=1.5)
    assert img.shape == (32, 32)
    assert img.dtype == np.float32
    assert np.all(img == 0.0)


def test_single_gaussian_normalised_to_amplitude():
    """A single interior Gaussian sums to its amplitude and peaks on it."""
    img = gaussian_image(_measure([2.5], [[0.5, 0.5]], (64, 64)), sigma_px=3.15)
    assert img.shape == (64, 64)
    assert abs(img.sum() - 2.5) < 1e-4
    peak_row, peak_col = np.unravel_index(img.argmax(), img.shape)
    assert abs(peak_row - 31.5) <= 1 and abs(peak_col - 31.5) <= 1


def test_undersampled_gaussian_preserves_interior_mass():
    """Discrete, not continuous, normalisation is needed for sharp renders."""
    img = gaussian_image(_measure([1.0], [[0.5, 0.5]], (64, 64)), sigma_px=0.315)
    assert img.sum() == pytest.approx(1.0, abs=1e-6)


def test_edge_gaussian_loses_only_off_frame_flux():
    center = gaussian_image(_measure([1.0], [[0.5, 0.5]], (64, 64)), sigma_px=1.89)
    edge = gaussian_image(_measure([1.0], [[0.0, 0.0]], (64, 64)), sigma_px=1.89)
    assert center.sum() == pytest.approx(1.0, abs=1e-6)
    # Pixel-centred sampling includes the PSF peak at the corner, so this is
    # above the continuous 1/4 limit but still strictly loses off-frame flux.
    assert 0.35 < edge.sum() < 0.38


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sigma_px": 0.0},
        {"sigma_px": np.nan},
        {"sigma_px": 1.0, "upsample": 0},
        {"sigma_px": 1.0, "upsample": 1.5},
    ],
)
def test_gaussian_image_rejects_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        gaussian_image(_rec(), **kwargs)


@pytest.mark.parametrize(
    ("a", "x"),
    [([np.nan], [[0.5, 0.5]]), ([1.0], [[np.inf, 0.5]])],
    ids=["nan_amplitude", "inf_position"],
)
def test_gaussian_image_rejects_non_finite_atoms(a, x):
    with pytest.raises(ValueError, match="finite"):
        gaussian_image(_measure(a, x, (32, 32)), sigma_px=1.5)


def test_gaussian_image_rejects_raw_arrays():
    with pytest.raises(TypeError, match="Reconstruction"):
        gaussian_image(np.ones(1), sigma_px=1.0)  # ty: ignore[invalid-argument-type]


def test_rectangular_output():
    """A (Ny, Nx) frame renders (Ny, Nx), with the row axis at the column pitch."""
    Ny, Nx = 32, 64
    range_y = Ny / Nx  # rows of Grid.unit(Nx) span [0, Ny/Nx]
    rec = _measure([1.0], [[0.5 * range_y, 0.5]], (Ny, Nx))
    img = gaussian_image(rec, sigma_px=3.15)
    assert img.shape == (Ny, Nx)
    assert img.dtype == np.float32
    # The row axis truncates more of the Gaussian's tails (half the extent).
    assert abs(img.sum() - 1.0) < 5e-2
    peak_row, peak_col = np.unravel_index(img.argmax(), img.shape)
    assert abs(peak_row - Ny // 2) <= 1
    assert abs(peak_col - Nx // 2) <= 1


def test_grid_origin_shifts_centres():
    """A non-zero grid origin is subtracted: x=1.5 on [1, 2] is the centre."""
    N = 64
    grid = Grid.from_bounds(1.0, 2.0, N)
    img = gaussian_image(_measure([1.0], [[1.5, 1.5]], (N, N), grid), sigma_px=3.15)
    peak = np.unravel_index(img.argmax(), img.shape)
    assert abs(peak[0] - (N - 1) / 2) <= 1 and abs(peak[1] - (N - 1) / 2) <= 1
    # Ignoring the origin would put the spike ~95 px out of frame.
    assert img.sum() == pytest.approx(1.0, abs=1e-3)


def test_grid_to_pixels_agrees_with_gaussian_image():
    """Grid.to_pixels agrees with where gaussian_image rasterises a spike."""
    Ny, Nx = 64, 96
    x = np.array([[0.3 * Ny / Nx, 0.7]])
    rows, cols = Grid.unit(Nx).to_pixels(x, (Ny, Nx)).T
    img = gaussian_image(_measure([1.0], x, (Ny, Nx)), sigma_px=0.95)
    peak_row, peak_col = np.unravel_index(img.argmax(), img.shape)
    assert abs(peak_row - rows[0]) <= 1
    assert abs(peak_col - cols[0]) <= 1


@pytest.mark.parametrize("upsample", [1, 4])
def test_gaussian_image_is_laid_out_like_splat(upsample):
    rec = _rec()
    img = gaussian_image(rec, sigma_px=0.5, upsample=upsample)
    ref = splat(rec, sigma_px=0.5, upsample=upsample)
    assert img.shape == ref.shape == (24 * upsample, 40 * upsample)
    assert np.unravel_index(img.argmax(), img.shape) == np.unravel_index(
        ref.argmax(), ref.shape
    )


def test_gaussian_image_of_a_stack_is_one_image():
    rec = _rec()
    stack = sfw.StackReconstruction.from_results([rec, rec], [1.0, 1.0])
    one = gaussian_image(rec, sigma_px=0.5)
    np.testing.assert_allclose(gaussian_image(stack, sigma_px=0.5), 2 * one, rtol=1e-6)


# ── save_super_resolved ──────────────────────────────────────────────────────


def test_save_super_resolved_writes_file(tmp_path):
    out = tmp_path / "render.png"
    img = save_super_resolved(_rec(), out, sigma_px=0.5, upsample=2)
    assert out.exists() and out.stat().st_size > 0
    assert img.shape == (48, 80)
    assert img.dtype == np.float32


# ── plot_overlay ────────────────────────────────────────────────────────────


def test_plot_overlay_returns_figure_no_acquisition():
    fig = plot_overlay(_rec(), title="test")
    assert isinstance(fig, plt.Figure)
    assert fig.axes[0].get_ylim() == (23.5, -0.5)  # row 0 at the top
    plt.close(fig)


@pytest.mark.parametrize("origin", ["upper", "lower"])
def test_plot_overlay_uses_source_pixels(origin):
    rec = _rec()
    fig = plot_overlay(rec, np.zeros(rec.shape), origin=origin)
    ax = fig.axes[0]
    np.testing.assert_allclose(
        ax.collections[0].get_offsets(), rec.to_pixels()[:, ::-1]
    )
    assert ax.images[0].origin == origin
    plt.close(fig)


def test_plot_overlay_rejects_raw_arrays_and_bad_origin():
    with pytest.raises(TypeError, match="Reconstruction"):
        plot_overlay(np.ones(1), np.zeros((1, 2)))  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="origin"):
        plot_overlay(_rec(), origin="left")  # ty: ignore[invalid-argument-type]
