"""Pure-numpy + matplotlib rendering for SFW measures.

This module has no Torch or JAX dependency, so the napari plugin and the
CLI can render reconstructions without pulling either backend in.

Two entry points:

- :func:`gaussian_image` rasterises an off-grid measure ``(a, x)`` onto a
  pixel grid via localised Gaussian splatting with discrete full-plane mass
  normalisation. Suitable for quantitative super-resolved exports.

- :func:`plot_overlay` produces a matplotlib figure overlaying the
  reconstructed Diracs on (an optional) acquisition image.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

# matplotlib is only required by save_super_resolved / plot_overlay; importing
# lazily inside those functions keeps `import sfw` cheap and matches the
# package's "matplotlib is an optional dep" promise.
if TYPE_CHECKING:
    import matplotlib.pyplot as plt


def gaussian_image(
    a: np.ndarray,
    x: np.ndarray,
    *,
    N: int,
    sigma: float,
    extent: tuple[float, float] = (0.0, 1.0),
    N_y: int | None = None,
) -> np.ndarray:
    """Rasterise a discrete measure as a sum of full-plane-normalised Gaussians.

    Parameters
    ----------
    a : (N,) amplitudes.
    x : (N, 2) positions; column 0 is the row (y) coordinate, column 1 the
        column (x) coordinate, both in the same units as ``extent``.
    N : column-axis grid size (``Nx``); the output width.
    sigma : Gaussian PSF parameter, in the same units as ``extent``.
    extent : (left, right) bounds of the column (x) axis. The row (y) axis
        inherits the same pixel pitch and spans
        ``[extent[0], extent[0] + (extent[1]-extent[0])*N_y/N]``.
    N_y : row-axis grid size (``Ny``). Defaults to ``N`` for a square output.

    Returns
    -------
    img : (N_y, N) float32 array, indexed [row=y, col=x]. Interior atoms sum
        to their amplitude; border atoms retain only their in-frame flux.
    """
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    x = np.asarray(x, dtype=np.float64).reshape(-1, 2)
    Ny = int(N) if N_y is None else int(N_y)
    Nx = int(N)
    if Ny <= 0 or Nx <= 0:
        raise ValueError("N and N_y must be > 0")
    if x.shape[0] != a.size:
        raise ValueError("a and x must contain the same number of atoms")
    if not np.isfinite(a).all() or not np.isfinite(x).all():
        raise ValueError("a and x must contain only finite values")
    if not np.isfinite(sigma) or sigma <= 0.0:
        raise ValueError("sigma must be finite and > 0")
    if not np.isfinite(extent).all() or not extent[1] > extent[0]:
        raise ValueError("extent must be finite with right > left")
    if a.size == 0:
        return np.zeros((Ny, Nx), dtype=np.float32)

    range_x = float(extent[1]) - float(extent[0])
    range_y = range_x * Ny / Nx
    sigma_f = float(sigma)
    dx = range_x / max(Nx - 1, 1)
    dy = range_y / max(Ny - 1, 1)
    # Eight standard deviations leaves < 1e-14 of the continuous Gaussian
    # tail.  The normaliser is evaluated on this *full-plane* lattice, while
    # only in-frame samples are written: edge emitters therefore lose exactly
    # their off-frame flux instead of being artificially brightened.
    radius_y = max(1, int(np.ceil(8.0 * sigma_f / dy)))
    radius_x = max(1, int(np.ceil(8.0 * sigma_f / dx)))
    img = np.zeros((Ny, Nx), dtype=np.float32)
    for amp, (yp, xp) in zip(a, x, strict=True):
        py = (yp - extent[0]) / dy
        px = (xp - extent[0]) / dx
        iy0 = int(np.floor(py))
        ix0 = int(np.floor(px))
        rows = np.arange(iy0 - radius_y, iy0 + radius_y + 1)
        cols = np.arange(ix0 - radius_x, ix0 + radius_x + 1)
        wy = np.exp(-0.5 * ((rows - py) * dy / sigma_f) ** 2)
        wx = np.exp(-0.5 * ((cols - px) * dx / sigma_f) ** 2)
        norm = float(wy.sum() * wx.sum())

        keep_y = (rows >= 0) & (rows < Ny)
        keep_x = (cols >= 0) & (cols < Nx)
        if np.any(keep_y) and np.any(keep_x):
            kernel = np.multiply.outer(wy[keep_y], wx[keep_x])
            img[np.ix_(rows[keep_y], cols[keep_x])] += (
                float(amp) * kernel / norm
            ).astype(np.float32)
    return img


def measure_to_pixels(
    x: np.ndarray,
    Ny: int,
    Nx: int,
    extent: tuple[float, float] = (0.0, 1.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Convert measure positions (domain units) to pixel coordinates.

    Uses the same ``(N-1)/range`` convention as the C++ forward model
    (``pixel_scale_x/y``) and :func:`gaussian_image` (``np.linspace``). Pixel
    pitch is isotropic, so for a non-square frame the row (y) axis spans
    ``[extent[0], extent[0] + range_x * Ny / Nx]`` while the column (x) axis
    spans ``extent``. A naive ``y * Ny`` therefore squashes one axis on
    rectangular frames (it looks like a transpose); this helper applies the
    correct per-axis scale.

    Parameters
    ----------
    x : (N, 2) positions; column 0 is the row (y) coordinate, column 1 the
        column (x) coordinate, both in ``extent`` units.
    Ny, Nx : frame shape (rows, columns).
    extent : (left, right) bounds of the column (x) axis.

    Returns
    -------
    rows, cols : (N,) float arrays of pixel coordinates (row, column).
    """
    x = np.asarray(x, dtype=np.float64).reshape(-1, 2)
    range_x = float(extent[1]) - float(extent[0])
    range_y = range_x * Ny / Nx
    rows = (x[:, 0] - extent[0]) * (Ny - 1) / range_y
    cols = (x[:, 1] - extent[0]) * (Nx - 1) / range_x
    return rows, cols


def save_super_resolved(
    a: np.ndarray,
    x: np.ndarray,
    output_path: str | Path,
    *,
    N: int,
    sigma: float,
    extent: tuple[float, float] = (0.0, 1.0),
    cmap: str = "hot",
    N_y: int | None = None,
) -> np.ndarray:
    """Render ``(a, x)`` to a ``(N_y or N) x N`` grid and write it as an image."""
    import matplotlib.pyplot as plt

    img = gaussian_image(a, x, N=N, sigma=sigma, extent=extent, N_y=N_y)
    vmax = float(img.max())
    plt.imsave(str(output_path), img, cmap=cmap, vmin=0.0, vmax=vmax)
    return img


def plot_overlay(
    a: np.ndarray,
    x: np.ndarray,
    acquis: np.ndarray | None = None,
    *,
    extent: tuple[float, float] = (0.0, 1.0),
    ax: plt.Axes | None = None,
    title: str | None = None,
):
    """Overlay reconstructed Diracs on an optional acquisition image.

    Returns the matplotlib ``Figure`` containing the plot.
    """
    import matplotlib.pyplot as plt

    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure

    if acquis is not None:
        acquis = np.asarray(acquis)
        im = ax.imshow(
            acquis,
            cmap="gray",
            extent=(extent[0], extent[1], extent[0], extent[1]),
            origin="lower",
        )
        fig.colorbar(im, ax=ax)

    a = np.asarray(a).reshape(-1)
    x = np.asarray(x).reshape(-1, 2)
    if a.size > 0:
        ax.scatter(
            x[:, 1],
            x[:, 0],
            marker="+",
            c="orange",
            label="Reconstructed Diracs",
            s=a * 100.0,
        )
        ax.legend()

    if title is not None:
        ax.set_title(title)
    return fig
