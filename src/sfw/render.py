"""Rendering of reconstructions.

Every function takes a :class:`sfw.Reconstruction`, a
:class:`sfw.StackReconstruction` or a list of reconstructions of one stack; the
grid and frame shape come from it, and widths are in source pixels.

- :func:`splat`, the main entry point, renders super-resolved images (C++,
  parallel over frames, one image per frame).
- :func:`upsampled_pixel_size`: size of a rendered pixel in source pixels, to
  place a render over its source image (e.g. a napari layer ``scale``).
- :func:`gaussian_image`: a pure-NumPy renderer of every atom on one image,
  with full-plane mass normalisation (border atoms keep only their in-frame
  flux), for quantitative exports; :func:`save_super_resolved` writes it to an
  image file.
- :func:`plot_overlay`: matplotlib overlay of atoms on an acquisition.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal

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
    rec : Reconstruction, StackReconstruction or sequence of Reconstruction
        One reconstruction, or several frames of one stack.
    sigma_px : float
        Width of each splat in *source* pixels, typically the localisation
        precision, a fraction of the PSF width.
    upsample : int
        Rendered pixels per source pixel along each axis.
    n_threads : int
        Threads across frames (0 = every core).
    radius_sigmas : float
        Splat window half-width; each window sums to the atom's amplitude.

    Returns
    -------
    ndarray
        float32, of shape ``(Ny*q, Nx*q)`` for one reconstruction, else
        ``(F, Ny*q, Nx*q)``. Pixel ``(0, 0)`` is centred on source pixel
        ``(0, 0)``; see :func:`upsampled_pixel_size` for the pixel size.
    """
    from sfw._backends import load_backend
    from sfw._validate import require_int, require_positive

    require_positive("sigma_px", sigma_px)
    require_int("upsample", upsample, min_value=1)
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


def _rasterise(
    a: np.ndarray,
    x: np.ndarray,
    *,
    N: int,
    sigma: float,
    extent: tuple[float, float],
    N_y: int,
) -> np.ndarray:
    """Sum of full-plane-normalised Gaussians on an ``(N_y, N)`` grid.

    ``x`` holds ``[y, x]`` positions and ``sigma`` a width, both in the units of
    ``extent``, the ``(first, last)`` column-centre coordinates. The row axis
    keeps the column pitch: it spans ``extent[0] + range_x * [0, N_y / N]``.
    """
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    x = np.asarray(x, dtype=np.float64).reshape(-1, 2)
    Ny, Nx = int(N_y), int(N)
    if not np.isfinite(a).all() or not np.isfinite(x).all():
        raise ValueError("amplitudes and positions must be finite")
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


def gaussian_image(
    rec: Reconstruction | StackReconstruction | Sequence[Reconstruction],
    *,
    sigma_px: float,
    upsample: int = 1,
) -> np.ndarray:
    """Rasterise every atom of ``rec`` on one image of full-plane-normalised
    Gaussians.

    Unlike :func:`splat`, which renders one image per frame with each window
    summing to the atom's amplitude, this renders all frames of a stack on a
    single image, and an atom near the border keeps only its in-frame flux.

    Parameters
    ----------
    rec : Reconstruction, StackReconstruction or sequence of Reconstruction
        What to render.
    sigma_px : float
        Gaussian width, in source pixels.
    upsample : int
        Rendered pixels per source pixel along each axis.

    Returns
    -------
    (Ny * upsample, Nx * upsample) ndarray
        float32, laid out like :func:`splat`: pixel ``(0, 0)`` is centred on
        source pixel ``(0, 0)``. Interior atoms sum to their amplitude.
    """
    from sfw._validate import require_int, require_positive

    require_positive("sigma_px", sigma_px)
    q = require_int("upsample", upsample, min_value=1)
    a, pos, _, grid, (ny, nx), _ = _flatten(rec)
    return _rasterise(
        a,
        pos,
        N=nx * q,
        N_y=ny * q,
        sigma=float(sigma_px) * grid.pitch,
        extent=grid.bounds(nx),
    )


def save_super_resolved(
    rec: Reconstruction | StackReconstruction | Sequence[Reconstruction],
    output_path: str | Path,
    *,
    sigma_px: float,
    upsample: int = 4,
    cmap: str = "hot",
) -> np.ndarray:
    """Render ``rec`` with :func:`gaussian_image`, write it as an image file
    (row 0 at the top) and return it."""
    import matplotlib.pyplot as plt

    img = gaussian_image(rec, sigma_px=sigma_px, upsample=upsample)
    vmax = float(img.max())
    plt.imsave(str(output_path), img, cmap=cmap, vmin=0.0, vmax=vmax)
    return img


def _marker_sizes(a: np.ndarray) -> np.ndarray | float:
    """Marker areas proportional to amplitude, 10 to 100 points squared."""
    peak = float(np.max(np.abs(a))) if a.size else 0.0
    if not peak > 0.0:
        return 30.0
    return 10.0 + 90.0 * np.abs(a) / peak


def plot_overlay(
    rec: Reconstruction | StackReconstruction | Sequence[Reconstruction],
    acquis: np.ndarray | None = None,
    *,
    ax: plt.Axes | None = None,
    title: str | None = None,
    origin: Literal["upper", "lower"] = "upper",
):
    """Overlay the atoms of ``rec`` on an optional acquisition image.

    Atoms are plotted in source-pixel coordinates, exactly over
    ``ax.imshow(acquis, origin=origin)``: row 0 at the top with
    ``origin="upper"`` (the default, as for camera frames), at the bottom with
    ``origin="lower"`` (the astronomy convention). Marker area grows with
    amplitude.

    Returns the matplotlib ``Figure`` containing the plot.
    """
    import matplotlib.pyplot as plt

    if origin not in ("upper", "lower"):
        raise ValueError(f"origin must be 'upper' or 'lower', got {origin!r}")
    a, pos, _, grid, shape, _ = _flatten(rec)
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure

    if acquis is not None:
        im = ax.imshow(np.asarray(acquis), cmap="gray", origin=origin)
        fig.colorbar(im, ax=ax)
    else:
        ny, nx = shape
        ax.set_xlim(-0.5, nx - 0.5)
        ax.set_ylim(*((ny - 0.5, -0.5) if origin == "upper" else (-0.5, ny - 0.5)))
        ax.set_aspect("equal")

    if a.size > 0:
        rows, cols = grid.to_pixels(pos, shape).T
        ax.scatter(
            cols,
            rows,
            marker="+",
            c="orange",
            label="Reconstructed Diracs",
            s=_marker_sizes(a),
        )
        ax.legend()

    if title is not None:
        ax.set_title(title)
    return fig
