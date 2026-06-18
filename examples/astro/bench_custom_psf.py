# -*- coding: utf-8 -*-
"""Speed/accuracy trade-off: fitted-Gaussian σ vs the true JWST PSF in C++.

The C++ SFW backend now convolves with an arbitrary PSF kernel (`psf=` in
:func:`sfw.create_runner`). This benchmark quantifies what that buys over the
Gaussian-σ approximation:

- **Synthetic (ground truth):** inject known Diracs convolved with the real JWST
  PSF + noise, reconstruct with (a) a fitted Gaussian σ and (b) the true PSF, and
  report localization RMSE, recovered count, residual RMS and solver runtime.
- **Real:** the F444W crop with both methods — clumps, residual RMS, runtime.

Usage
-----
    STPSF_PATH=$PWD/../stpsf-data uv run python examples/astro/bench_custom_psf.py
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


def _greedy_match(rec_x, gt_x, Nx, tol_px=2.0):
    """Greedy nearest-neighbour match; returns (rmse_px, n_matched)."""
    if rec_x.size == 0:
        return np.inf, 0
    rec_px = rec_x * (Nx - 1)
    gt_px = gt_x * (Nx - 1)
    used = np.zeros(len(rec_px), dtype=bool)
    errs = []
    for g in gt_px:
        d = np.linalg.norm(rec_px - g, axis=1)
        d[used] = np.inf
        j = int(np.argmin(d))
        if d[j] <= tol_px:
            used[j] = True
            errs.append(d[j])
    rmse = float(np.sqrt(np.mean(np.square(errs)))) if errs else np.inf
    return rmse, len(errs)


def synthetic(kernel, *, N=128, K=30, noise=0.01, regul=1e-3, max_spikes=80, seed=0):
    rng = np.random.default_rng(seed)
    # Well-spread positions away from the border.
    gt = rng.uniform(0.1, 0.9, size=(K, 2))
    a = rng.uniform(0.6, 1.0, size=K)
    img = astro.psf_forward(a, gt, N, N, kernel)
    img = img + noise * img.max() * rng.standard_normal((N, N))

    sigma = astro.fit_gaussian_sigma(kernel) / N
    run_g = sfw.create_runner(
        N, N, 0.0, 1.0, sigma, backend="cpp", max_spikes=max_spikes
    )
    run_k = sfw.create_runner(
        N, N, 0.0, 1.0, sigma, backend="cpp", max_spikes=max_spikes, psf=kernel
    )
    rg, rk = run_g(img, regul), run_k(img, regul)

    out = {}
    for name, res, model_fn in (
        (
            "gaussian",
            rg,
            lambda r: astro.gaussian_forward(
                r.a, np.asarray(r.x).reshape(-1, 2), N, N, sigma=sigma
            ),
        ),
        (
            "true_psf",
            rk,
            lambda r: astro.psf_forward(
                r.a, np.asarray(r.x).reshape(-1, 2), N, N, kernel
            ),
        ),
    ):
        x = np.asarray(res.x).reshape(-1, 2)
        rmse, n_match = _greedy_match(x, gt, N)
        out[name] = dict(
            n=res.n_spikes,
            n_match=n_match,
            rmse=rmse,
            resid=_rms(img - model_fn(res)),
            runtime=res.runtime,
        )
    return out, K


def real(image, kernel, *, regul=8e-2, max_spikes=200):
    img = astro.load_fits_image(image, normalize=True)
    Ny, Nx = _even(img.shape[0]), _even(img.shape[1])
    img = img[:Ny, :Nx]
    sigma = astro.fit_gaussian_sigma(kernel) / Nx
    run_g = sfw.create_runner(
        Ny, Nx, 0.0, 1.0, sigma, backend="cpp", max_spikes=max_spikes
    )
    run_k = sfw.create_runner(
        Ny, Nx, 0.0, 1.0, sigma, backend="cpp", max_spikes=max_spikes, psf=kernel
    )
    rg, rk = run_g(img, regul), run_k(img, regul)
    resid_g = img - astro.gaussian_forward(
        rg.a, np.asarray(rg.x).reshape(-1, 2), Ny, Nx, sigma=sigma
    )
    resid_k = img - astro.psf_forward(
        rk.a, np.asarray(rk.x).reshape(-1, 2), Ny, Nx, kernel
    )
    return img, (rg, resid_g), (rk, resid_k)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image", type=Path, default=_DATA / "crop_clumpy_no_bg.fits")
    p.add_argument("--filter", default="F444W")
    p.add_argument(
        "--psf-size", type=int, default=41, help="trim the JWST PSF stamp to this"
    )
    p.add_argument(
        "--out", type=Path, default=Path("reconstructions/bench_custom_psf.png")
    )
    args = p.parse_args()

    try:
        import stpsf  # noqa: F401

        kernel = astro.prepare_psf_kernel(
            astro.jwst_psf_stpsf(args.filter), size=args.psf_size
        )
        src = f"stpsf {args.filter}"
    except ImportError:
        kernel = astro.prepare_psf_kernel(
            astro.jwst_psf_from_fits(_DATA / "PSF_F444W.fits"), size=args.psf_size
        )
        src = "PSF_F444W.fits"
    print(
        f"[+] PSF: {src}, kernel {kernel.shape}, "
        f"fitted σ={astro.fit_gaussian_sigma(kernel):.3f} px"
    )

    # ── Synthetic ground-truth benchmark ─────────────────────────────────────
    syn, K = synthetic(kernel)
    print(f"\n=== Synthetic (K={K} injected, true JWST PSF) ===")
    h = f"{'method':<12}{'found/K':>10}{'RMSE(px)':>10}{'resid RMS':>12}{'runtime(s)':>12}"
    print(h)
    for name in ("gaussian", "true_psf"):
        d = syn[name]
        found = f"{d['n_match']}/{K}"
        print(
            f"{name:<12}{found:>10}{d['rmse']:>10.3f}"
            f"{d['resid']:>12.4g}{d['runtime']:>12.3f}"
        )

    # ── Real crop ────────────────────────────────────────────────────────────
    img, (rg, resid_g), (rk, resid_k) = real(args.image, kernel)
    print(f"\n=== Real ({args.image.name}) ===")
    print(
        f"{'method':<12}{'clumps':>8}{'resid RMS':>12}{'max|η|':>9}{'runtime(s)':>12}"
    )
    print(
        f"{'gaussian':<12}{rg.n_spikes:>8}{_rms(resid_g):>12.4g}{rg.max_eta:>9.3f}{rg.runtime:>12.3f}"
    )
    print(
        f"{'true_psf':<12}{rk.n_spikes:>8}{_rms(resid_k):>12.4g}{rk.max_eta:>9.3f}{rk.runtime:>12.3f}"
    )

    # ── Figure ───────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    axes[0].imshow(kernel, cmap="hot", origin="lower")
    axes[0].set_title(f"JWST PSF kernel ({src})")
    sfw.render.plot_overlay(
        rg.a, rg.x, img, ax=axes[1], title=f"Gaussian-σ ({rg.n_spikes})"
    )
    sfw.render.plot_overlay(
        rk.a, rk.x, img, ax=axes[2], title=f"true PSF ({rk.n_spikes})"
    )
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=120)
    print(f"\n[+] Saved figure -> {args.out}")


if __name__ == "__main__":
    main()
