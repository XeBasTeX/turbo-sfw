# -*- coding: utf-8 -*-
"""JWST clump detection with Sliding Frank-Wolfe — port of OPS_tuto_clumps.ipynb.

Adapts the old ``ops-astro`` torch ``offgrid`` notebook onto the packaged C++
SFW backend (``sfw.create_runner(backend="cpp")``). Loads a background-subtracted
NIRCam F444W crop, runs SFW with an isotropic-Gaussian PSF, then plots the
detections, residual, dual certificate and a super-resolved render.

Usage
-----
    uv run python examples/astro/clump_reconstruction.py \
        --image ../ops-astro/data/crop_clumpy_no_bg.fits

Notebook-cell mapping: FITS load (Cell 4) -> :func:`sfw.astro.load_fits_image`;
PSF σ (Cell 12) -> ``--fwhm`` / σ; SFW (Cell 13) -> ``create_runner``;
certificate (Cell 14) -> :func:`sfw.astro.dual_certificate`; overlay/residual/
super-res (Cells 15-20) -> :mod:`sfw.render` + matplotlib.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: save figures, never open a window
import matplotlib.pyplot as plt
import numpy as np

import sfw
from sfw import astro

_DEFAULT_IMAGE = (
    Path(__file__).resolve().parents[2].parent / "ops-astro/data/crop_clumpy_no_bg.fits"
)


def _even(n: int) -> int:
    return n if n % 2 == 0 else n - 1


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image", type=Path, default=_DEFAULT_IMAGE, help="FITS crop")
    p.add_argument(
        "--fwhm", type=float, default=5.0, help="PSF FWHM in pixels (notebook: 5)"
    )
    p.add_argument("--regul", type=float, default=8e-2, help="L1 regularisation λ")
    p.add_argument("--max-spikes", type=int, default=200, help="max SFW iterations")
    p.add_argument("--backend", default="cpp", choices=["cpp", "ceres", "jax", "torch"])
    p.add_argument(
        "--super-factor", type=int, default=10, help="super-resolution factor"
    )
    p.add_argument("--out", type=Path, default=Path("reconstructions/clumps.png"))
    args = p.parse_args()

    # ── Load & crop to even dims (C++ backend requires even Ny, Nx) ──────────
    img = astro.load_fits_image(args.image, normalize=True)
    Ny, Nx = _even(img.shape[0]), _even(img.shape[1])
    img = img[:Ny, :Nx]
    print(f"[+] {args.image.name}: {Ny}x{Nx}, range [{img.min():.3g}, {img.max():.3g}]")

    # ── PSF σ (Gaussian, normalised domain [0, 1]) ───────────────────────────
    sigma_px = args.fwhm / 2.3548
    sigma = astro.sigma_px_to_norm(sigma_px, Nx)
    print(f"[+] PSF: FWHM={args.fwhm} px -> σ={sigma_px:.3f} px -> σ_norm={sigma:.4f}")

    # ── Run SFW ──────────────────────────────────────────────────────────────
    run = sfw.create_runner(
        Ny, Nx, 0.0, 1.0, sigma, backend=args.backend, max_spikes=args.max_spikes
    )
    res = run(img, args.regul)
    print(
        f"[+] SFW: {res.n_spikes} clumps, max|η|={res.max_eta:.3f} "
        f"({'converged' if res.max_eta < 1.0 else 'not converged'}), "
        f"runtime={res.runtime:.2f}s"
    )

    a, x = np.asarray(res.a), np.asarray(res.x)

    # ── Diagnostics ──────────────────────────────────────────────────────────
    model = astro.gaussian_forward(a, x, Ny, Nx, sigma=sigma)
    residual = img - model
    eta = astro.dual_certificate(img, a, x, sigma=sigma, regul=args.regul)
    Nsr = Nx * args.super_factor
    super_img = sfw.render.gaussian_image(
        a, x, N=Nsr, sigma=sigma / 4, N_y=Ny * args.super_factor
    )

    # ── Plot ─────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    ext = (0.0, 1.0, 0.0, 1.0)
    axes[0, 0].imshow(img, cmap="hot", origin="lower", extent=ext)
    axes[0, 0].set_title("Acquisition (F444W crop)")
    sfw.render.plot_overlay(
        a, x, img, ax=axes[0, 1], title=f"{res.n_spikes} detected clumps"
    )
    im = axes[0, 2].imshow(model, cmap="hot", origin="lower", extent=ext)
    axes[0, 2].set_title("SFW model Φ(m)")
    fig.colorbar(im, ax=axes[0, 2])
    im = axes[1, 0].imshow(residual, cmap="seismic", origin="lower", extent=ext)
    axes[1, 0].set_title(f"Residual (RMS={np.sqrt(np.mean(residual**2)):.3g})")
    fig.colorbar(im, ax=axes[1, 0])
    im = axes[1, 1].imshow(
        eta, cmap="seismic", origin="lower", extent=ext, vmin=-1.2, vmax=1.2
    )
    axes[1, 1].set_title(f"Dual certificate η (max|η|={np.abs(eta).max():.3f})")
    fig.colorbar(im, ax=axes[1, 1])
    axes[1, 2].imshow(super_img, cmap="hot", origin="lower", extent=ext)
    axes[1, 2].set_title(f"Super-resolved (×{args.super_factor})")
    fig.tight_layout()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=120)
    print(f"[+] Saved figure -> {args.out}")


if __name__ == "__main__":
    main()
