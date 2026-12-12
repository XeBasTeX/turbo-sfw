"""Rendering of reconstructions.

- :func:`splat`, the main entry point, renders a :class:`sfw.Reconstruction`,
  a :class:`sfw.StackReconstruction` or a list of reconstructions as
  super-resolved images (C++, parallel over frames).
- :func:`upsampled_pixel_size`: size of a rendered pixel in source pixels, to
  place a render over its source image (e.g. a napari layer ``scale``).
- :func:`gaussian_image`: a pure-NumPy single-image renderer with full-plane
  mass normalisation (border atoms keep only their in-frame flux), suited to
  quantitative exports with arbitrary ``extent``.
- :func:`plot_overlay`: matplotlib overlay of atoms on an acquisition.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

# matplotlib is only required by save_super_resolved / plot_overlay; importing
# lazily inside those functions keeps `import sfw` cheap.
if TYPE_CHECKING:
    import matplotlib.pyplot as plt

    from sfw.grid import Grid
    from sfw.pipeline import StackReconstruction
    from sfw.result import Reconstruction


def upsampled_pixel_size(shape: tuple[int, int], upsample: int) -> tuple[float, float]:
    """``(dy, dx)`` size of a :func:`splat` pixel, in source pixels.

    A render maps the ``N`` source pixel centres onto ``N * upsample`` pixel
    centres spanning the same extent, so a rendered pixel is
    ``(N - 1) / (N * upsample - 1)`` source pixels: slightly more than
    ``1 / upsample``. Use it as the scale of a layer overlaid on the source.
    """
    ny, nx = (int(n) for n in shape)
    q = int(upsample)
    return (ny - 1) / (ny * q - 1), (nx - 1) / (nx * q - 1)


def _flatten(
    rec,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, Grid, tuple[int, int], bool]:
    """``(a, positions, offsets, grid, shape, single)`` for any result type."""
    from sfw.pipeline import StackReconstruction
    from sfw.result import Reconstruction

    if isinstance(rec, Reconstruction):
        offsets = np.array([0, rec.n_spikes], dtype=np.int64)
        return rec.a, rec.positions, offsets, rec.grid, rec.shape, True
    if isinstance(rec, StackReconstruction):
        counts = np.bincount(rec.frame_idx, minlength=rec.n_frames)
        offsets = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
        return rec.a, rec.positions, offsets, rec.grid, rec.shape, False
    if (
        isinstance(rec, Sequence)
        and rec
        and all(isinstance(r, Reconstruction) for r in rec)
    ):
        first = rec[0]
        if any(r.grid != first.grid or r.shape != first.shape for r in rec):
            raise ValueError("all reconstructions must share one grid and frame shape")
        offsets = np.concatenate(([0], np.cumsum([r.n_spikes for r in rec]))).astype(
            np.int64
        )
        a = np.concatenate([r.a for r in rec])
        pos = np.concatenate([r.positions for r in rec])
        return a, pos, offsets, first.grid, first.shape, False
    raise TypeError(
        "expected a Reconstruction, a StackReconstruction or a non-empty list of "
        f"Reconstruction, got {type(rec).__name__}"
    )


def splat(
    rec: Reconstruction | StackReconstruction | Sequence[Reconstruction],
    *,
    sigma_px: float,
    upsample: int = 4,
    n_threads: int = 0,
    radius_sigmas: float = 4.0,
) -> np.ndarray:
    """Render atoms as Gaussian splats on an ``upsample``-times finer grid.

    Parameters
    ----------
    rec : one reconstruction, or several frames of one stack.
    sigma_px : width of each splat in *source* pixels, typically the
        localisation precision, a fraction of the PSF width.
    upsample : rendered pixels per source pixel along each axis.
    n_threads : threads across frames (0 = every core).
    radius_sigmas : splat window half-width; each window sums to the atom's
        amplitude.

    Returns
    -------
    float32 array of shape ``(Ny*q, Nx*q)`` for one reconstruction, else
    ``(F, Ny*q, Nx*q)``. Pixel ``(0, 0)`` is centred on source pixel
    ``(0, 0)``; see :func:`upsampled_pixel_size` for the pixel size.
    """
    from sfw._backends import load_backend

    if not (np.isfinite(sigma_px) and sigma_px > 0.0):
        raise ValueError(f"sigma_px must be finite and > 0, got {sigma_px!r}")
    if int(upsample) != upsample or upsample < 1:
        raise ValueError(f"upsample must be an int >= 1, got {upsample!r}")
    a, pos, offsets, grid, shape, single = _flatten(rec)
    ny, nx = shape
    gauche, droit = grid.bounds(nx)
    out = load_backend("cpp").render_splat(
        np.ascontiguousarray(a, dtype=np.float64),
        np.ascontiguousarray(pos, dtype=np.float64).reshape(-1, 2),
        offsets,
        ny * int(upsample),
        nx * int(upsample),
        gauche,
        droit,
        float(sigma_px) * grid.pitch,
        int(n_threads),
        float(radius_sigmas),
    )
    return out[0] if single else out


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

    Same convention as :meth:`sfw.Grid.to_pixels`, for callers holding an
    ``extent`` rather than a :class:`sfw.Grid`: the ``(N-1)/range`` scale of the
    C++ forward model (``pixel_scale_x/y``) and :func:`gaussian_image`. Pixel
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
        # The row axis keeps the column pitch, so a rectangular frame spans
        # [extent[0], extent[0] + range_x * Ny / Nx] vertically.
        ny, nx = acquis.shape[:2]
        top = extent[0] + (extent[1] - extent[0]) * ny / nx
        im = ax.imshow(
            acquis,
            cmap="gray",
            extent=(extent[0], extent[1], extent[0], top),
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
