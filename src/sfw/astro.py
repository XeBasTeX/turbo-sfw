"""Astronomy helpers: FITS I/O and JWST-PSF handling for the SFW backends.

This module ports the JWST clump-detection workflow (originally the
``ops-astro`` torch ``offgrid`` notebooks) onto the packaged ``sfw`` backends.

The SFW forward operator is **isotropic-Gaussian only** in every backend (see
``cpp_sfw_common.hpp::build_psf``). Rather than refactor the C++ kernel for a
non-Gaussian PSF (the larger effort tracked in ``JWST.md``), we bridge the real
JWST PSF into the Gaussian model by fitting an **effective Gaussian σ**:

- :func:`jwst_psf_stpsf` / :func:`jwst_psf_from_fits` obtain the real PSF (the
  ``stpsf`` PSF is field-of-view dependent — it varies with ``detector_position``).
- :func:`fit_gaussian_sigma` collapses a PSF stamp to a single σ in pixels.
- :func:`build_sigma_map` samples σ over a grid of detector positions and returns
  a :class:`scipy.interpolate.RegularGridInterpolator` so σ can vary across the
  field, and :func:`run_field_dependent` runs SFW patch-by-patch with the local σ.

``stpsf`` and ``matplotlib`` are optional (the ``astro`` extra) and imported
lazily; the FITS path needs only ``astropy`` (pulled in via ``photutils``).
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from sfw.psf import _FWHM_TO_SIGMA

# Default location of the bundled stpsf reference data, relative to the repo
# (../stpsf-data alongside turbo_sfw/). Used when STPSF_PATH is unset.
_DEFAULT_STPSF_DATA = Path(__file__).resolve().parents[3] / "stpsf-data"


# ── FITS I/O ─────────────────────────────────────────────────────────────────


def load_fits_image(
    path: str | Path, hdu: int = 0, *, normalize: bool = True
) -> np.ndarray:
    """Load a 2-D image from a FITS file.

    Parameters
    ----------
    path      : FITS file path.
    hdu       : HDU index to read (default 0, the primary HDU).
    normalize : scale the image to ``[0, 1]`` by its max (matches the notebook
                preprocessing). NaN/inf are replaced by 0 first.

    Returns
    -------
    (Ny, Nx) float64 array.
    """
    from astropy.io import fits

    with fits.open(path, ignore_missing_simple=True) as hdul:
        data = np.asarray(hdul[hdu].data, dtype=np.float64)
    if data.ndim > 2:  # collapse a trailing cube axis to its first plane
        data = data[tuple([0] * (data.ndim - 2))]
    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    if normalize:
        peak = float(data.max())
        if peak > 0.0:
            data = data / peak
    return data


# ── JWST PSF acquisition ─────────────────────────────────────────────────────


def jwst_psf_from_fits(path: str | Path, hdu: int = 0) -> np.ndarray:
    """Load an empirical JWST PSF stamp from a FITS file, normalised to sum 1.

    e.g. ``ops-astro/data/PSF_F444W.fits``.
    """
    psf = load_fits_image(path, hdu, normalize=False)
    total = float(psf.sum())
    if total > 0.0:
        psf = psf / total
    return psf


def jwst_psf_stpsf(
    filt: str = "F444W",
    *,
    instrument: str = "NIRCam",
    detector_position: tuple[float, float] = (1024.0, 1024.0),
    fov_pixels: int = 63,
    oversample: int = 4,
    stpsf_data_dir: str | Path | None = None,
) -> np.ndarray:
    """Generate a detector-sampled JWST PSF with ``stpsf`` (formerly WebbPSF).

    The PSF is **field-of-view dependent**: it changes with ``detector_position``
    ``(x, y)`` in detector pixels. Returned at the detector pixel scale (the
    oversampled simulation is binned back down), normalised to sum 1.

    Requires the optional ``stpsf`` dependency (``pip install og-smlm[astro]``)
    and a reference-data directory (the bundled ``stpsf-data/`` is used by
    default if ``$STPSF_PATH`` is unset).
    """
    data_dir = (
        Path(stpsf_data_dir) if stpsf_data_dir is not None else _DEFAULT_STPSF_DATA
    )
    if "STPSF_PATH" not in os.environ and data_dir.is_dir():
        os.environ["STPSF_PATH"] = str(data_dir)

    try:
        import stpsf
    except ImportError as exc:  # pragma: no cover - exercised only without extra
        raise ImportError(
            "jwst_psf_stpsf requires the `stpsf` package — install with "
            "`pip install og-smlm[astro]`."
        ) from exc

    try:
        inst = getattr(stpsf, instrument)()
    except AttributeError as exc:
        raise ValueError(
            f"unknown stpsf instrument {instrument!r} "
            "(expected e.g. 'NIRCam', 'MIRI', 'NIRISS')"
        ) from exc
    inst.filter = filt
    inst.detector_position = (float(detector_position[0]), float(detector_position[1]))

    hdul = inst.calc_psf(fov_pixels=fov_pixels, oversample=oversample)

    # Prefer a detector-sampled extension so the returned σ is in detector
    # pixels regardless of `oversample`; fall back to the primary HDU.
    names = [h.name for h in hdul]
    ext = 0
    for cand in ("DET_DIST", "DET_SAMP"):
        if cand in names:
            ext = names.index(cand)
            break
    psf = np.asarray(hdul[ext].data, dtype=np.float64)
    total = float(psf.sum())
    if total > 0.0:
        psf = psf / total
    return psf


# ── Effective Gaussian σ fit (bridge to the Gaussian-only backend) ───────────


def fit_gaussian_sigma(psf_image: np.ndarray, *, fit_shape: int | None = None) -> float:
    """Fit a circular Gaussian to a centred PSF stamp; return σ in stamp pixels.

    Uses the same ``photutils`` path as :func:`sfw.psf.estimate_psf_sigma`
    (``fit_fwhm`` with a ``CircularGaussianPRF``), centred on the PSF peak.
    """
    from photutils.psf import fit_fwhm

    img = np.nan_to_num(np.asarray(psf_image, dtype=np.float64))
    if img.ndim != 2:
        raise ValueError("psf_image must be 2-D")

    # Peak pixel as the fit centre (row, col) -> photutils xypos is (x=col, y=row).
    ypos, xpos = (float(v) for v in np.unravel_index(int(np.argmax(img)), img.shape))

    if fit_shape is None:
        side = min(img.shape)
        side = min(side, 21)
        fit_shape = side if side % 2 == 1 else side - 1  # fit_shape must be odd

    fwhm = fit_fwhm(img, xypos=[(xpos, ypos)], fwhm=3.0, fit_shape=fit_shape)
    return float(np.atleast_1d(fwhm)[0]) * _FWHM_TO_SIGMA


def sigma_px_to_norm(sigma_px: float, n_ech: int) -> float:
    """Convert a σ in detector pixels to the normalised-domain σ the runner wants.

    Mirrors ``SIGMA = sigma_px / N_ECH`` used by the SMLM example drivers
    (``examples/smlm_real_data_*.py``).
    """
    return float(sigma_px) / float(n_ech)


# ── Field-dependent σ map (FoV variation via interpolation) ───────────────────


@dataclass
class SigmaMap:
    """Effective Gaussian σ across the detector field, built by :func:`build_sigma_map`.

    Callable as ``sigma_map([[row, col], ...]) -> σ(px)`` (delegates to the
    underlying :class:`scipy.interpolate.RegularGridInterpolator`); the raw
    samples are exposed via ``sigma_grid`` / ``rows`` / ``cols`` for plotting.
    """

    interp: Callable[..., np.ndarray]  # scipy RegularGridInterpolator
    sigma_grid: np.ndarray
    rows: np.ndarray
    cols: np.ndarray

    def __call__(self, points) -> np.ndarray:
        return np.asarray(self.interp(points))

    def at(self, row: float, col: float) -> float:
        """σ (px) at a single ``(row, col)`` detector point, as a scalar.

        Note this is in *detector* coordinates; see :func:`run_field_dependent`
        for why a :class:`SigmaMap` is not itself a valid ``sigma_px_fn``.
        """
        return float(np.asarray(self.interp([[row, col]])).reshape(())[()])


def build_sigma_map(
    filt: str = "F444W",
    *,
    grid: tuple[int, int] = (5, 5),
    det_shape: tuple[int, int] = (2048, 2048),
    margin: int = 128,
    **psf_kwargs,
) -> SigmaMap:
    """Sample the effective Gaussian σ across the detector field of view.

    Generates a ``grid`` of ``stpsf`` PSFs over the detector, fits σ (in detector
    pixels) at each, and returns a :class:`SigmaMap` wrapping a
    :class:`scipy.interpolate.RegularGridInterpolator` ``σ(row, col)`` (linear,
    extrapolating outside the sampled box).

    Requires the optional ``stpsf`` dependency.
    """
    from scipy.interpolate import RegularGridInterpolator

    rows = np.linspace(margin, det_shape[0] - margin, grid[0])
    cols = np.linspace(margin, det_shape[1] - margin, grid[1])
    sigma_grid = np.empty((grid[0], grid[1]), dtype=np.float64)
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            # stpsf detector_position is (x=col, y=row).
            psf = jwst_psf_stpsf(filt, detector_position=(c, r), **psf_kwargs)
            sigma_grid[i, j] = fit_gaussian_sigma(psf)

    interp = RegularGridInterpolator(
        (rows, cols), sigma_grid, bounds_error=False, fill_value=None
    )
    return SigmaMap(interp=interp, sigma_grid=sigma_grid, rows=rows, cols=cols)


@dataclass
class FieldResult:
    """Result of :func:`run_field_dependent` — positions in global image pixels."""

    a: np.ndarray  # (n,) amplitudes
    x: np.ndarray  # (n, 2) [row, col] in full-image pixel coordinates
    n_spikes: int
    sigma_px: np.ndarray = field(  # (n,) per-atom σ in pixels (the patch's σ)
        default_factory=lambda: np.zeros((0,), dtype=np.float64)
    )
    patch_sigmas: list[float] = field(default_factory=list)
    # Set only when run with a per-patch true PSF (``psf_fn``): the index into
    # ``patch_kernels`` for each atom, and the kernel used by each patch.
    patch_index: np.ndarray = field(
        default_factory=lambda: np.zeros((0,), dtype=np.int64)
    )
    patch_kernels: list[np.ndarray] = field(default_factory=list)


def _even(n: int) -> int:
    """Largest even integer <= n (the C++ backend requires even Ny, Nx)."""
    return n if n % 2 == 0 else n - 1


def run_field_dependent(
    image: np.ndarray,
    sigma_px_fn=None,
    *,
    psf_fn=None,
    regul: float,
    n_patch: tuple[int, int] = (2, 2),
    overlap: int = 16,
    backend: str = "cpp",
    **runner_kwargs,
) -> FieldResult:
    """Run SFW patch-by-patch with a locally-appropriate PSF per patch.

    Realises field-dependent PSF handling: each patch is reconstructed with the
    PSF appropriate to its location, instead of one global PSF. Choose one of:

    - ``sigma_px_fn`` — a Gaussian whose σ varies across the field, or
    - ``psf_fn`` — the **true** (e.g. JWST) PSF kernel varying across the field
      (C++ backend only). The merge_dist scale hint is the kernel's fitted σ.

    Parameters
    ----------
    image       : (Ny, Nx) acquisition.
                  Both dimensions must be even because the C++ FFT backend
                  requires even patches; pad explicitly before calling when
                  needed so the edge-data policy remains caller-controlled.
    sigma_px_fn : callable ``(row_px, col_px) -> σ in image pixels``. NB: a bare
                  :class:`SigmaMap` is **not** a valid ``sigma_px_fn`` — it is
                  keyed on *detector* coordinates and takes an array of points,
                  not two scalars. Wrap it to map image px → detector px, e.g.::

                      def sigma_px_fn(row, col):
                          det_row = dr0 + (row / Ny) * (dr1 - dr0)
                          det_col = dc0 + (col / Nx) * (dc1 - dc0)
                          return sigma_map.at(det_row, det_col)
    psf_fn      : callable ``(row_px, col_px) -> (kh, kw) PSF kernel`` giving the
                  local PSF stamp at an image pixel (mutually exclusive with
                  ``sigma_px_fn``). Residuals can be formed with
                  :func:`field_model_psf`.
    regul       : L1 regularisation weight λ.
    n_patch     : (n_rows, n_cols) tiling of the image.
    overlap     : halo (px) added around each tile so atoms near a seam see full
                  context; detections in the halo are dropped to avoid duplicates.
    backend     : SFW backend passed to :func:`sfw.create_runner` (default cpp).
    **runner_kwargs : forwarded to :func:`sfw.create_runner` (e.g. ``max_spikes``).

    Returns
    -------
    :class:`FieldResult` with positions in full-image pixel coordinates.
    """
    from sfw import Grid, create_runner

    if (sigma_px_fn is None) == (psf_fn is None):
        raise ValueError("pass exactly one of sigma_px_fn or psf_fn")

    img = np.asarray(image, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError(f"image must be 2-D, got shape {img.shape}")
    Ny, Nx = img.shape
    if Ny < 2 or Nx < 2 or Ny % 2 != 0 or Nx % 2 != 0:
        raise ValueError(
            "run_field_dependent requires even Ny and Nx (both at least 2); "
            "padding is intentionally left to the caller to avoid inventing "
            "edge data"
        )
    row_edges = np.linspace(0, Ny, n_patch[0] + 1).round().astype(int)
    col_edges = np.linspace(0, Nx, n_patch[1] + 1).round().astype(int)

    all_a: list[np.ndarray] = []
    all_x: list[np.ndarray] = []
    all_s: list[np.ndarray] = []
    all_idx: list[np.ndarray] = []
    patch_sigmas: list[float] = []
    patch_kernels: list[np.ndarray] = []

    for pi in range(n_patch[0]):
        for pj in range(n_patch[1]):
            cr0, cr1 = row_edges[pi], row_edges[pi + 1]  # core (no halo)
            cc0, cc1 = col_edges[pj], col_edges[pj + 1]
            r0 = max(0, cr0 - overlap)
            c0 = max(0, cc0 - overlap)
            # Add the halo, clamp to the image, and trim the haloed patch to even
            # extent (the C++ backend requires even Ny, Nx).
            r1 = r0 + _even(min(Ny, cr1 + overlap) - r0)
            c1 = c0 + _even(min(Nx, cc1 + overlap) - c0)
            # Contiguous copy: a column-sliced view is not C-contiguous, and the
            # C++ backend maps the buffer by raw pointer.
            patch = np.ascontiguousarray(img[r0:r1, c0:c1])
            Nyp, Nxp = patch.shape
            if Nyp < 2 or Nxp < 2:
                continue

            # Local PSF at the patch centre. Run on a pixel-unit domain
            # (gauche=0, droit=Nxp) so σ and positions stay in pixels.
            center_row = 0.5 * (cr0 + cr1)
            center_col = 0.5 * (cc0 + cc1)
            kernel = None
            if psf_fn is not None:
                kernel = np.asarray(psf_fn(center_row, center_col), dtype=np.float64)
                # The C++ forward requires the kernel to fit the patch; trim
                # (centre-crop) any stamp larger than this (edge/small) patch.
                if kernel.shape[0] > Nyp or kernel.shape[1] > Nxp:
                    kernel = prepare_psf_kernel(kernel, size=min(Nyp, Nxp))
                sigma_px = fit_gaussian_sigma(kernel)  # merge_dist scale hint
            else:
                assert sigma_px_fn is not None  # guaranteed by the XOR check above
                sigma_px = float(
                    np.asarray(sigma_px_fn(center_row, center_col)).reshape(())
                )
            patch_sigmas.append(sigma_px)

            kw = dict(runner_kwargs)
            if kernel is not None:
                kw["psf"] = kernel
            # Pixel-unit domain: bounds [0, Nxp] make one grid unit one pixel,
            # so sigma_px and the returned positions are already in pixels.
            grid = Grid.from_bounds(0.0, float(Nxp), Nxp)
            run = create_runner(grid, sigma_px, backend=backend, **kw)
            res = run(patch, regul)
            if res.n_spikes == 0:
                continue

            # reshape: a single-spike result can come back flat as (2,).
            x = np.asarray(res.x, dtype=np.float64).reshape(-1, 2)  # domain [0,Nxp]
            a = np.asarray(res.a, dtype=np.float64).reshape(-1)
            # Convert domain positions to exact patch-pixel indices (the solver's
            # pixel_scale = (N-1)/range with range = Nxp), then offset to global
            # pixels — so downstream models render atoms where they were fit.
            row_g = r0 + x[:, 0] * (Nyp - 1) / Nyp
            col_g = c0 + x[:, 1] * (Nxp - 1) / Nxp
            # Keep only detections whose centre lies in this patch's core region
            # (halo detections belong to a neighbour and would be double-counted).
            keep = (row_g >= cr0) & (row_g < cr1) & (col_g >= cc0) & (col_g < cc1)
            n_keep = int(np.count_nonzero(keep))
            if n_keep == 0:
                continue
            all_a.append(a[keep])
            all_x.append(np.column_stack((row_g[keep], col_g[keep])))
            all_s.append(np.full(n_keep, sigma_px))
            if kernel is not None:
                all_idx.append(np.full(n_keep, len(patch_kernels), dtype=np.int64))
                patch_kernels.append(kernel)

    if all_a:
        out_a = np.concatenate(all_a)
        out_x = np.concatenate(all_x)
        out_s = np.concatenate(all_s)
        out_idx = np.concatenate(all_idx) if all_idx else np.zeros((0,), dtype=np.int64)
    else:
        out_a = np.zeros((0,), dtype=np.float64)
        out_x = np.zeros((0, 2), dtype=np.float64)
        out_s = np.zeros((0,), dtype=np.float64)
        out_idx = np.zeros((0,), dtype=np.int64)
    return FieldResult(
        a=out_a,
        x=out_x,
        n_spikes=int(out_a.size),
        sigma_px=out_s,
        patch_sigmas=patch_sigmas,
        patch_index=out_idx,
        patch_kernels=patch_kernels,
    )


# ── numpy diagnostics (shared by the example scripts) ────────────────────────


def _psf_freq(
    Ny: int, Nx: int, gauche: float, droit: float, sigma: float
) -> np.ndarray:
    """rfft2 of the normalised periodic Gaussian PSF — matches C++ ``build_psf``."""
    range_x = droit - gauche
    range_y = range_x * Ny / Nx
    ti = np.arange(Ny) / Ny
    ti = np.where(ti > 0.5, ti - 1.0, ti) * range_y
    tj = np.arange(Nx) / Nx
    tj = np.where(tj > 0.5, tj - 1.0, tj) * range_x
    TI, TJ = np.meshgrid(ti, tj, indexing="ij")
    h = np.exp(-(TI**2 + TJ**2) / (2.0 * sigma**2))
    h /= h.sum()
    return np.fft.rfft2(h)


def _scatter(a, x, Ny, Nx, gauche, droit) -> np.ndarray:
    """Bilinear scatter of atoms ``(a, x)`` onto the pixel grid (matches phi_fwd)."""
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    x = np.asarray(x, dtype=np.float64).reshape(-1, 2)
    sp = np.zeros((Ny, Nx), dtype=np.float64)
    if a.size:
        range_x = droit - gauche
        range_y = range_x * Ny / Nx
        sc_y = (Ny - 1) / range_y
        sc_x = (Nx - 1) / range_x
        for ak, (yp, xp) in zip(a, x, strict=True):
            pi = (yp - gauche) * sc_y
            pj = (xp - gauche) * sc_x
            i0 = int(np.clip(int(pi), 0, Ny - 2))
            j0 = int(np.clip(int(pj), 0, Nx - 2))
            di = float(np.clip(pi - i0, 0.0, 1.0))
            dj = float(np.clip(pj - j0, 0.0, 1.0))
            sp[i0, j0] += ak * (1 - di) * (1 - dj)
            sp[i0 + 1, j0] += ak * di * (1 - dj)
            sp[i0, j0 + 1] += ak * (1 - di) * dj
            sp[i0 + 1, j0 + 1] += ak * di * dj
    return sp


def _scatter_px(a, x_px, Ny, Nx) -> np.ndarray:
    """Bilinear scatter at **pixel** coordinates (row, col), domain-free.

    Unlike :func:`_scatter`, positions are exact pixel indices (unit pixel
    scale on both axes), so it composes with a pixel-stepped PSF freq for the
    field-dependent models where atoms are stored in global pixel coordinates.
    """
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    x = np.asarray(x_px, dtype=np.float64).reshape(-1, 2)
    sp = np.zeros((Ny, Nx), dtype=np.float64)
    for ak, (pi, pj) in zip(a, x, strict=True):
        i0 = int(np.clip(int(pi), 0, Ny - 2))
        j0 = int(np.clip(int(pj), 0, Nx - 2))
        di = float(np.clip(pi - i0, 0.0, 1.0))
        dj = float(np.clip(pj - j0, 0.0, 1.0))
        sp[i0, j0] += ak * (1 - di) * (1 - dj)
        sp[i0 + 1, j0] += ak * di * (1 - dj)
        sp[i0, j0 + 1] += ak * (1 - di) * dj
        sp[i0 + 1, j0 + 1] += ak * di * dj
    return sp


def _domain(grid, Nx: int, gauche: float, droit: float) -> tuple[float, float]:
    """Resolve the (gauche, droit) pair from an optional :class:`sfw.Grid`.

    These low-level mirrors keep the explicit scalars — ``Nx`` is right there in
    the signature, so the pair is unambiguous here — and accept ``grid=`` so a
    ``Grid`` built for the solver can drive them without manual conversion.
    """
    if grid is None:
        return gauche, droit
    return grid.bounds(Nx)


def gaussian_forward(
    a: np.ndarray,
    x: np.ndarray,
    Ny: int,
    Nx: int,
    *,
    grid=None,
    gauche: float = 0.0,
    droit: float = 1.0,
    sigma: float,
) -> np.ndarray:
    """Numpy reimplementation of the backend forward operator Φ(a, x).

    Bilinear scatter onto the pixel grid + FFT convolution with the normalised
    Gaussian PSF (matches ``phi_fwd`` in ``cpp_sfw_common.hpp``). Used by the
    examples to compute residuals and dual certificates.

    Pass either ``grid`` (a :class:`sfw.Grid`) or the ``gauche``/``droit`` pair.
    """
    gauche, droit = _domain(grid, Nx, gauche, droit)
    sp = _scatter(a, x, Ny, Nx, gauche, droit)
    h_f = _psf_freq(Ny, Nx, gauche, droit, sigma)
    return np.fft.irfft2(h_f * np.fft.rfft2(sp), s=(Ny, Nx))


def _kernel_freq(Ny: int, Nx: int, kernel: np.ndarray) -> np.ndarray:
    """rfft2 of an arbitrary PSF stamp embedded centred-at-origin, sum-normalised.

    Matches the C++ ``build_psf_from_kernel`` (FFT-shift wrap-around convention),
    so :func:`psf_forward` reproduces the C++ custom-PSF forward operator.
    """
    kernel = np.asarray(kernel, dtype=np.float64)
    kh, kw = kernel.shape
    if kh > Ny or kw > Nx:
        raise ValueError("PSF kernel is larger than the frame (kh<=Ny, kw<=Nx)")
    h = np.zeros((Ny, Nx), dtype=np.float64)
    cy, cx = kh // 2, kw // 2
    rows = (np.arange(kh) - cy) % Ny
    cols = (np.arange(kw) - cx) % Nx
    h[np.ix_(rows, cols)] = kernel
    total = h.sum()
    if not total > 0:
        raise ValueError("PSF kernel sums to zero")
    h /= total
    return np.fft.rfft2(h)


def psf_forward(
    a: np.ndarray,
    x: np.ndarray,
    Ny: int,
    Nx: int,
    kernel: np.ndarray,
    *,
    grid=None,
    gauche: float = 0.0,
    droit: float = 1.0,
) -> np.ndarray:
    """Forward operator Φ(a, x) convolving with an arbitrary PSF ``kernel``.

    Non-Gaussian analogue of :func:`gaussian_forward`; matches the C++ custom-PSF
    path (`psf=` in :func:`sfw.create_runner`). Use it to synthesise data with a
    real JWST PSF and to compute residuals of a custom-PSF reconstruction.

    Pass either ``grid`` (a :class:`sfw.Grid`) or the ``gauche``/``droit`` pair.
    """
    gauche, droit = _domain(grid, Nx, gauche, droit)
    sp = _scatter(a, x, Ny, Nx, gauche, droit)
    h_f = _kernel_freq(Ny, Nx, kernel)
    return np.fft.irfft2(h_f * np.fft.rfft2(sp), s=(Ny, Nx))


def prepare_psf_kernel(psf: np.ndarray, size: int | None = None) -> np.ndarray:
    """Center-crop a PSF stamp to an odd ``size`` (if given) and sum-normalise.

    Trimming the faint wings keeps the embedded kernel small (cheaper FFT setup)
    without changing the core. ``size=None`` only normalises.
    """
    psf = np.nan_to_num(np.asarray(psf, dtype=np.float64))
    if psf.ndim != 2:
        raise ValueError("psf must be 2-D")
    if size is not None:
        size = int(size)
        if size % 2 == 0:
            size -= 1
        if size < 1:
            raise ValueError("size must permit at least a 1x1 odd PSF kernel")
        cy, cx = (np.array(psf.shape) - 1) // 2
        h = min(size, psf.shape[0]) // 2
        w = min(size, psf.shape[1]) // 2
        psf = psf[cy - h : cy + h + 1, cx - w : cx + w + 1]
    total = psf.sum()
    if total > 0:
        psf = psf / total
    return psf


def field_model(fr: FieldResult, Ny: int, Nx: int) -> np.ndarray:
    """Forward model of a Gaussian-σ :func:`run_field_dependent` result.

    Atoms (in global pixel coordinates) are grouped by their per-patch σ and
    splatted with a pixel-stepped Gaussian of that width. Use this for the
    ``sigma_px_fn=`` path; for a ``psf_fn=`` (true-PSF) result use
    :func:`field_model_psf`.
    """
    if fr.patch_kernels:
        raise ValueError(
            "field_model is for a Gaussian-σ result; this FieldResult carries "
            "per-patch PSF kernels — use field_model_psf instead."
        )
    model = np.zeros((Ny, Nx), dtype=np.float64)
    if fr.n_spikes == 0:
        return model
    for s in np.unique(fr.sigma_px):
        mask = fr.sigma_px == s
        # range_x = Nx makes _psf_freq pixel-stepped, so σ is in pixels and the
        # positions (pixels) compose with _scatter_px without a domain rescale.
        h_f = _psf_freq(Ny, Nx, 0.0, float(Nx), float(s))
        sp = _scatter_px(fr.a[mask], fr.x[mask], Ny, Nx)
        model += np.fft.irfft2(h_f * np.fft.rfft2(sp), s=(Ny, Nx))
    return model


def field_model_psf(fr: FieldResult, Ny: int, Nx: int) -> np.ndarray:
    """Forward model of a per-patch *true-PSF* :func:`run_field_dependent` result.

    Atoms (global pixel coordinates) are grouped by their patch and convolved
    with that patch's PSF kernel. Requires ``fr`` from a ``psf_fn=`` run (it
    carries ``patch_index`` / ``patch_kernels``).
    """
    if not fr.patch_kernels:
        raise ValueError(
            "field_model_psf needs a per-patch-PSF result (run with psf_fn=)"
        )
    model = np.zeros((Ny, Nx), dtype=np.float64)
    if fr.n_spikes == 0:
        return model
    for k, kernel in enumerate(fr.patch_kernels):
        mask = fr.patch_index == k
        if np.any(mask):
            h_f = _kernel_freq(Ny, Nx, kernel)
            sp = _scatter_px(fr.a[mask], fr.x[mask], Ny, Nx)
            model += np.fft.irfft2(h_f * np.fft.rfft2(sp), s=(Ny, Nx))
    return model


def dual_certificate(
    acquis: np.ndarray,
    a: np.ndarray,
    x: np.ndarray,
    *,
    grid=None,
    gauche: float = 0.0,
    droit: float = 1.0,
    sigma: float,
    regul: float,
) -> np.ndarray:
    """Frank-Wolfe selection certificate η = Φ*(y − Φ(m)) / λ.

    This is the atom-selection certificate (the old notebook's ``offgrid.etak``):
    the data residual correlated with the PSF and scaled by λ. Its argmax is the
    next candidate Dirac, and ``max|η| ≤ 1`` at convergence (no atom improves the
    objective). It is *not* the support-pinned KKT certificate that equals ±1 on
    the active support — at the exact solution the residual is ≈0, so η ≈ 0.
    """
    acquis = np.asarray(acquis, dtype=np.float64)
    Ny, Nx = acquis.shape
    gauche, droit = _domain(grid, Nx, gauche, droit)
    model = gaussian_forward(a, x, Ny, Nx, gauche=gauche, droit=droit, sigma=sigma)
    residual = acquis - model
    h_f = _psf_freq(Ny, Nx, gauche, droit, sigma)
    eta = np.fft.irfft2(h_f * np.fft.rfft2(residual), s=(Ny, Nx)) / regul
    return eta
