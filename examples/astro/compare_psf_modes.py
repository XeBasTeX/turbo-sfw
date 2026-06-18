# -*- coding: utf-8 -*-
"""Compare three reconstructions of the same crop:

  1. **Gaussian** — fitted-Gaussian σ (the approximation);
  2. **true PSF** — the real JWST PSF kernel, single PSF for the whole frame;
  3. **true PSF (FoV)** — the JWST PSF varying across the field, applied
     patch-by-patch (``run_field_dependent(psf_fn=…)``).

Produces a 2×3 figure: detections overlaid on the crop (top) and the data
residual (bottom) for each mode.

Usage
-----
    STPSF_PATH=$PWD/../stpsf-data uv run python examples/astro/compare_psf_modes.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import sfw
from sfw import astro

_DATA = Path(__file__).resolve().parents[2].parent / "ops-astro/data"


def _even(n: int) -> int:
    return n if n % 2 == 0 else n - 1


def _rms(r: np.ndarray) -> float:
    return float(np.sqrt(np.mean(r**2)))


def _overlay(ax, img, x_px, a, title):
    ax.imshow(img, cmap="hot", origin="lower")
    if len(a):
        ax.scatter(x_px[:, 1], x_px[:, 0], marker="+", c="cyan", s=np.asarray(a) * 60)
    ax.set_title(title)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image", type=Path, default=_DATA / "crop_clumpy_no_bg.fits")
    p.add_argument("--filter", default="F444W")
    p.add_argument("--regul", type=float, default=8e-2)
    p.add_argument("--max-spikes", type=int, default=200)
    p.add_argument("--psf-size", type=int, default=41)
    p.add_argument("--n-patch", type=int, nargs=2, default=[2, 2])
    p.add_argument("--overlap", type=int, default=16, help="patch halo (px)")
    p.add_argument("--det-region", type=int, nargs=4, default=[0, 2048, 0, 2048])
    p.add_argument(
        "--out", type=Path, default=Path("reconstructions/compare_psf_modes.png")
    )
    args = p.parse_args()

    try:
        import stpsf  # noqa: F401
    except ImportError:
        print("[!] stpsf not installed — install with `uv pip install -e '.[astro]'`.")
        return

    img = astro.load_fits_image(args.image, normalize=True)
    Ny, Nx = _even(img.shape[0]), _even(img.shape[1])
    img = img[:Ny, :Nx]
    dr0, dr1, dc0, dc1 = args.det_region

    def psf_at(row, col):
        det = (dc0 + (col / Nx) * (dc1 - dc0), dr0 + (row / Ny) * (dr1 - dr0))
        return astro.prepare_psf_kernel(
            astro.jwst_psf_stpsf(args.filter, detector_position=det), size=args.psf_size
        )

    kernel_c = psf_at(Ny / 2, Nx / 2)  # PSF at the field centre
    sigma = astro.fit_gaussian_sigma(kernel_c) / Nx
    print(f"[+] {args.image.name} {Ny}x{Nx}; centre σ={sigma * Nx:.3f} px")

    # 1. Gaussian σ
    run_g = sfw.create_runner(
        Ny, Nx, 0.0, 1.0, sigma, backend="cpp", max_spikes=args.max_spikes
    )
    rg = run_g(img, args.regul)
    xg = np.asarray(rg.x).reshape(-1, 2)
    resid_g = img - astro.gaussian_forward(rg.a, xg, Ny, Nx, sigma=sigma)

    # 2. True PSF (single)
    run_t = sfw.create_runner(
        Ny, Nx, 0.0, 1.0, sigma, backend="cpp", max_spikes=args.max_spikes, psf=kernel_c
    )
    rt = run_t(img, args.regul)
    xt = np.asarray(rt.x).reshape(-1, 2)
    resid_t = img - astro.psf_forward(rt.a, xt, Ny, Nx, kernel_c)

    # 3. True PSF, FoV-dependent (per patch)
    fr = astro.run_field_dependent(
        img,
        psf_fn=psf_at,
        regul=args.regul,
        n_patch=(int(args.n_patch[0]), int(args.n_patch[1])),
        overlap=args.overlap,
        max_spikes=args.max_spikes,
    )
    resid_f = img - astro.field_model_psf(fr, Ny, Nx)
    sg = np.array([astro.fit_gaussian_sigma(k) for k in fr.patch_kernels])
    print(
        f"[+] FoV patch σ range: {sg.min():.3f}–{sg.max():.3f} px "
        f"(±{100 * (sg.max() - sg.min()) / sg.mean():.1f}%)"
    )

    print("\n=== reconstruction comparison ===")
    print(f"{'mode':<18}{'clumps':>8}{'resid RMS':>12}")
    print(f"{'gaussian':<18}{rg.n_spikes:>8}{_rms(resid_g):>12.4g}")
    print(f"{'true PSF':<18}{rt.n_spikes:>8}{_rms(resid_t):>12.4g}")
    print(f"{'true PSF (FoV)':<18}{fr.n_spikes:>8}{_rms(resid_f):>12.4g}")

    # Figure (all in pixel coordinates).
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    _overlay(axes[0, 0], img, xg * (Nx - 1), rg.a, f"Gaussian σ ({rg.n_spikes})")
    _overlay(axes[0, 1], img, xt * (Nx - 1), rt.a, f"true PSF ({rt.n_spikes})")
    _overlay(axes[0, 2], img, fr.x, fr.a, f"true PSF — FoV ({fr.n_spikes})")
    vmax = max(np.abs(resid_g).max(), np.abs(resid_t).max(), np.abs(resid_f).max())
    for ax, r, t in (
        (axes[1, 0], resid_g, f"Gaussian residual (RMS={_rms(resid_g):.3g})"),
        (axes[1, 1], resid_t, f"true PSF residual (RMS={_rms(resid_t):.3g})"),
        (axes[1, 2], resid_f, f"true PSF FoV residual (RMS={_rms(resid_f):.3g})"),
    ):
        im = ax.imshow(r, cmap="seismic", origin="lower", vmin=-vmax, vmax=vmax)
        ax.set_title(t)
        fig.colorbar(im, ax=ax)
    fig.tight_layout()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=120)
    print(f"\n[+] Saved figure -> {args.out}")


if __name__ == "__main__":
    main()
