# -*- coding: utf-8 -*-
"""Compare a hand-guessed Gaussian PSF against a JWST-PSF-derived Gaussian σ.

Runs SFW twice on the same NIRCam F444W crop:

  A. *naive* — σ from a hand-picked FWHM (the notebook's 5 px guess);
  B. *JWST-fit* — σ fitted to the real JWST PSF (from ``stpsf`` if installed,
     else the empirical ``PSF_F444W.fits`` stamp), bridged into the
     Gaussian-only forward model via :func:`sfw.astro.fit_gaussian_sigma`.

Reports detection count, residual RMS and dual-certificate max for each, and
saves an overlay comparison figure.

Usage
-----
    uv run python examples/astro/compare_psf.py

Caveat: ``fit_gaussian_sigma`` returns σ in the *PSF stamp's* pixels. The
``stpsf`` path returns a detector-sampled PSF (same scale as the crop), so its σ
is directly usable. For an empirical FITS PSF of unknown oversampling, pass
``--psf-oversample`` to rescale to detector pixels.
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


def _run(img, Ny, Nx, sigma, regul, max_spikes):
    run = sfw.create_runner(
        Ny, Nx, 0.0, 1.0, sigma, backend="cpp", max_spikes=max_spikes
    )
    res = run(img, regul)
    a, x = np.asarray(res.a), np.asarray(res.x)
    residual = img - astro.gaussian_forward(a, x, Ny, Nx, sigma=sigma)
    eta = astro.dual_certificate(img, a, x, sigma=sigma, regul=regul)
    return res, residual, float(np.abs(eta).max())


def _jwst_sigma_px(args, Nx) -> tuple[float, str]:
    """Return (σ in detector pixels, label) from stpsf or the empirical FITS."""
    try:
        psf = astro.jwst_psf_stpsf(
            args.filter, detector_position=tuple(args.detector_position)
        )
        return astro.fit_gaussian_sigma(psf), f"stpsf {args.filter}"
    except ImportError:
        print("[!] stpsf not installed — falling back to empirical PSF_F444W.fits")
        psf = astro.jwst_psf_from_fits(_DATA / "PSF_F444W.fits")
        sigma_stamp = astro.fit_gaussian_sigma(psf)
        return sigma_stamp / args.psf_oversample, "PSF_F444W.fits"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image", type=Path, default=_DATA / "crop_clumpy_no_bg.fits")
    p.add_argument("--fwhm", type=float, default=5.0, help="naive PSF FWHM (px)")
    p.add_argument("--regul", type=float, default=8e-2)
    p.add_argument("--max-spikes", type=int, default=200)
    p.add_argument("--filter", default="F444W")
    p.add_argument("--detector-position", type=float, nargs=2, default=[1024.0, 1024.0])
    p.add_argument(
        "--psf-oversample", type=float, default=1.0, help="FITS PSF oversampling"
    )
    p.add_argument("--out", type=Path, default=Path("reconstructions/compare_psf.png"))
    args = p.parse_args()

    img = astro.load_fits_image(args.image, normalize=True)
    Ny, Nx = _even(img.shape[0]), _even(img.shape[1])
    img = img[:Ny, :Nx]

    # A — naive guess
    sig_a_px = args.fwhm / 2.3548
    sig_a = astro.sigma_px_to_norm(sig_a_px, Nx)

    # B — JWST-PSF fit
    sig_b_px, label_b = _jwst_sigma_px(args, Nx)
    sig_b = astro.sigma_px_to_norm(sig_b_px, Nx)

    print(
        f"[A] naive   : FWHM={args.fwhm} px -> σ={sig_a_px:.3f} px  (σ_norm={sig_a:.4f})"
    )
    print(f"[B] {label_b:<12}: σ={sig_b_px:.3f} px  (σ_norm={sig_b:.4f})")

    res_a, resid_a, eta_a = _run(img, Ny, Nx, sig_a, args.regul, args.max_spikes)
    res_b, resid_b, eta_b = _run(img, Ny, Nx, sig_b, args.regul, args.max_spikes)

    def rms(r):
        return float(np.sqrt(np.mean(r**2)))

    print("\n=== comparison ===")
    print(f"{'method':<16}{'σ(px)':>8}{'spikes':>8}{'resid RMS':>12}{'max|η|':>9}")
    print(
        f"{'A naive':<16}{sig_a_px:>8.3f}{res_a.n_spikes:>8}{rms(resid_a):>12.4g}{eta_a:>9.3f}"
    )
    print(
        f"{'B ' + label_b:<16}{sig_b_px:>8.3f}{res_b.n_spikes:>8}{rms(resid_b):>12.4g}{eta_b:>9.3f}"
    )

    fig, axes = plt.subplots(2, 2, figsize=(11, 10))
    sfw.render.plot_overlay(
        res_a.a,
        res_a.x,
        img,
        ax=axes[0, 0],
        title=f"A: naive FWHM={args.fwhm}px ({res_a.n_spikes} clumps)",
    )
    sfw.render.plot_overlay(
        res_b.a,
        res_b.x,
        img,
        ax=axes[0, 1],
        title=f"B: {label_b} ({res_b.n_spikes} clumps)",
    )
    im = axes[1, 0].imshow(resid_a, cmap="seismic", origin="lower", extent=(0, 1, 0, 1))
    axes[1, 0].set_title(f"A residual (RMS={rms(resid_a):.3g})")
    fig.colorbar(im, ax=axes[1, 0])
    im = axes[1, 1].imshow(resid_b, cmap="seismic", origin="lower", extent=(0, 1, 0, 1))
    axes[1, 1].set_title(f"B residual (RMS={rms(resid_b):.3g})")
    fig.colorbar(im, ax=axes[1, 1])
    fig.tight_layout()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=120)
    print(f"\n[+] Saved figure -> {args.out}")


if __name__ == "__main__":
    main()
