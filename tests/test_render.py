"""Tests for ``sfw.render`` — pure-numpy rasterisation and matplotlib overlay.

The render module has no Torch / JAX dependency, so it can be tested without
loading either heavyweight backend.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # headless backend for plot_overlay tests

import matplotlib.pyplot as plt
import numpy as np
import pytest

from sfw.render import (
    gaussian_image,
    measure_to_pixels,
    plot_overlay,
    save_super_resolved,
)

# ── gaussian_image ──────────────────────────────────────────────────────────


def test_empty_measure_returns_zeros():
    img = gaussian_image(np.array([]), np.zeros((0, 2)), N=32, sigma=0.05)
    assert img.shape == (32, 32)
    assert img.dtype == np.float32
    assert np.all(img == 0.0)


def test_single_gaussian_normalised_to_amplitude():
    """A single normalised Gaussian must sum to its amplitude."""
    a = np.array([2.5])
    x = np.array([[0.5, 0.5]])
    img = gaussian_image(a, x, N=64, sigma=0.05)
    assert img.shape == (64, 64)
    # Each kernel is normalised to sum 1, then multiplied by amplitude.
    assert abs(img.sum() - 2.5) < 1e-4
    # Peak is at the spike position (row=y, col=x for an [i,j] index).
    peak_row, peak_col = np.unravel_index(img.argmax(), img.shape)
    # Allow ±1 pixel for grid quantisation.
    assert abs(peak_row - 32) <= 1 and abs(peak_col - 32) <= 1


def test_multispike_sums_individual_contributions():
    a = np.array([1.0, 1.0, 1.0])
    x = np.array([[0.2, 0.2], [0.5, 0.5], [0.8, 0.8]])
    img = gaussian_image(a, x, N=64, sigma=0.05)
    # Sum of three unit-amplitude normalised Gaussians ≈ 3.0.
    assert abs(img.sum() - 3.0) < 1e-3


def test_undersampled_gaussian_preserves_interior_mass():
    """Discrete, not continuous, normalisation is needed for sharp renders."""
    img = gaussian_image(np.array([1.0]), np.array([[0.5, 0.5]]), N=64, sigma=0.005)
    assert img.sum() == pytest.approx(1.0, abs=1e-6)


def test_edge_gaussian_loses_only_off_frame_flux():
    center = gaussian_image(np.array([1.0]), np.array([[0.5, 0.5]]), N=64, sigma=0.03)
    edge = gaussian_image(np.array([1.0]), np.array([[0.0, 0.0]]), N=64, sigma=0.03)
    assert center.sum() == pytest.approx(1.0, abs=1e-6)
    # Pixel-centred sampling includes the PSF peak at the corner, so this is
    # above the continuous 1/4 limit but still strictly loses off-frame flux.
    assert 0.35 < edge.sum() < 0.38


@pytest.mark.parametrize(
    "kwargs",
    [
        {"N": 0, "sigma": 0.05},
        {"N": 32, "sigma": 0.0},
        {"N": 32, "sigma": 0.05, "extent": (1.0, 0.0)},
    ],
)
def test_gaussian_image_rejects_invalid_geometry(kwargs):
    with pytest.raises(ValueError):
        gaussian_image(np.array([1.0]), np.array([[0.5, 0.5]]), **kwargs)


def test_rectangular_output():
    """gaussian_image with N_y != N produces a (N_y, N) image and centres the
    spike at the row-axis half-extent (which is half-extent * Ny/Nx)."""
    a = np.array([1.0])
    Nx, Ny = 64, 32
    # Row-axis range under isotropic pitch: range_y = range_x * Ny/Nx.
    range_y = 1.0 * Ny / Nx
    x = np.array([[0.5 * range_y, 0.5]])
    img = gaussian_image(a, x, N=Nx, N_y=Ny, sigma=0.05)
    assert img.shape == (Ny, Nx)
    assert img.dtype == np.float32
    # Mass conservation still holds (kernel normalised over full plane).
    # The rectangular case truncates more of the Gaussian's tails on the
    # row axis (half-extent only), so the discrete sum is slightly under 1.
    assert abs(img.sum() - 1.0) < 5e-2
    peak_row, peak_col = np.unravel_index(img.argmax(), img.shape)
    # Peak sits near the centre of the rectangular grid.
    assert abs(peak_row - Ny // 2) <= 1
    assert abs(peak_col - Nx // 2) <= 1


def test_extent_shifts_centres():
    """Same x in a different extent should map to a different pixel."""
    a = np.array([1.0])
    x = np.array([[0.5, 0.5]])
    img_unit = gaussian_image(a, x, N=64, sigma=0.05, extent=(0.0, 1.0))
    img_shifted = gaussian_image(a, x, N=64, sigma=0.05, extent=(0.0, 2.0))

    peak_unit = np.unravel_index(img_unit.argmax(), img_unit.shape)
    peak_shifted = np.unravel_index(img_shifted.argmax(), img_shifted.shape)
    # (0.5, 0.5) is the centre of [0,1]² but quarter-way of [0,2]².
    assert peak_shifted[0] < peak_unit[0]


# ── measure_to_pixels ────────────────────────────────────────────────────────


def test_measure_to_pixels_square_uses_n_minus_1():
    """Square frame: positions in [0,1] map to [0, N-1] (the (N-1) convention)."""
    rows, cols = measure_to_pixels(np.array([[0.0, 0.0], [1.0, 1.0]]), 256, 256)
    np.testing.assert_allclose(rows, [0.0, 255.0])
    np.testing.assert_allclose(cols, [0.0, 255.0])


def test_measure_to_pixels_rectangular_no_transpose():
    """Rectangular frame: the y-domain max (Ny/Nx) maps to row Ny-1, and x=1
    maps to col Nx-1 — i.e. per-axis scaling, not a squashed/transposed map."""
    Ny, Nx = 128, 256
    range_y = Ny / Nx  # y-domain is [0, Ny/Nx]
    rows, cols = measure_to_pixels(
        np.array([[0.0, 0.0], [range_y, 1.0], [range_y / 2, 0.5]]), Ny, Nx
    )
    np.testing.assert_allclose(rows, [0.0, Ny - 1, (Ny - 1) / 2])
    np.testing.assert_allclose(cols, [0.0, Nx - 1, (Nx - 1) / 2])


def test_measure_to_pixels_inverts_gaussian_image_grid():
    """measure_to_pixels agrees with where gaussian_image rasterises a spike."""
    Ny, Nx = 64, 96
    range_y = Ny / Nx
    x = np.array([[0.3 * range_y, 0.7]])
    rows, cols = measure_to_pixels(x, Ny, Nx)
    img = gaussian_image(np.array([1.0]), x, N=Nx, N_y=Ny, sigma=0.01)
    peak_row, peak_col = np.unravel_index(img.argmax(), img.shape)
    assert abs(peak_row - rows[0]) <= 1
    assert abs(peak_col - cols[0]) <= 1


# ── plot_overlay ────────────────────────────────────────────────────────────


def test_plot_overlay_returns_figure_no_acquisition():
    a = np.array([1.0, 0.5])
    x = np.array([[0.3, 0.3], [0.7, 0.7]])
    fig = plot_overlay(a, x, title="test")
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_plot_overlay_returns_figure_with_acquisition():
    a = np.array([1.0])
    x = np.array([[0.5, 0.5]])
    acquis = np.zeros((16, 16), dtype=np.float32)
    fig = plot_overlay(a, x, acquis=acquis)
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


# ── save_super_resolved ──────────────────────────────────────────────────────


def test_save_super_resolved_writes_file(tmp_path):
    a = np.array([1.0])
    x = np.array([[0.5, 0.5]])
    out = tmp_path / "render.png"
    img = save_super_resolved(a, x, out, N=64, sigma=0.05)
    assert out.exists() and out.stat().st_size > 0
    assert img.shape == (64, 64)
    assert img.dtype == np.float32
