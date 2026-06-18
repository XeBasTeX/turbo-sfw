# -*- coding: utf-8 -*-
"""Non-FoV vs field-dependent (FoV) PSF — speed / accuracy / clump comparison.

Both reconstructions go through the **same patching path**
(:func:`sfw.astro.run_field_dependent`); the only difference is whether the
Gaussian σ is held constant (non-FoV, σ at the field centre) or varies per patch
from the interpolated σ-map (FoV). This isolates the effect of field dependence
from the patching mechanism. A full-frame single-σ run is also timed as a
patching-overhead reference.

Metrics: wall-clock runtime, number of clumps, and data residual RMS (lower =
the model explains more of the image).

Usage
-----
    STPSF_PATH=$PWD/../stpsf-data uv run python examples/astro/compare_fov.py
"""

from __future__ import annotations

import argparse
import time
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


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image", type=Path, default=_DATA / "large_cutout_nohdr.fits")
    p.add_argument("--filter", default="F444W")
    p.add_argument("--regul", type=float, default=8e-2)
    p.add_argument("--max-spikes", type=int, default=300)
    p.add_argument("--n-patch", type=int, nargs=2, default=[2, 2])
    p.add_argument("--overlap", type=int, default=16)
    p.add_argument("--grid", type=int, nargs=2, default=[3, 3])
    p.add_argument("--det-region", type=int, nargs=4, default=[0, 2048, 0, 2048])
    p.add_argument("--out", type=Path, default=Path("reconstructions/compare_fov.png"))
    args = p.parse_args()

    try:
        import stpsf  # noqa: F401
    except ImportError:
        print("[!] stpsf not installed — install with `uv pip install -e '.[astro]'`.")
        return

    img = astro.load_fits_image(args.image, normalize=True)
    Ny, Nx = _even(img.shape[0]), _even(img.shape[1])
    img = img[:Ny, :Nx]
    print(f"[+] {args.image.name}: {Ny}x{Nx}")

    # σ across the field (timed separately — it is a one-off preprocessing cost).
    t0 = time.perf_counter()
    sigma_map = astro.build_sigma_map(args.filter, grid=tuple(args.grid))
    t_map = time.perf_counter() - t0
    sg = sigma_map.sigma_grid
    print(
        f"[+] σ-map ({args.grid[0]}x{args.grid[1]} stpsf PSFs) in {t_map:.1f}s: "
        f"σ={sg.min():.3f}–{sg.max():.3f} px (±{100 * (sg.max() - sg.min()) / sg.mean():.1f}%)"
    )

    dr0, dr1, dc0, dc1 = args.det_region

    def sigma_fov(row, col):
        det_row = dr0 + (row / Ny) * (dr1 - dr0)
        det_col = dc0 + (col / Nx) * (dc1 - dc0)
        return float(sigma_map([[det_row, det_col]])[0])

    sig_center = sigma_fov(Ny / 2, Nx / 2)

    def sigma_const(row, col):
        return sig_center

    n_patch = (int(args.n_patch[0]), int(args.n_patch[1]))

    # 1) non-FoV: constant σ, patched.
    t0 = time.perf_counter()
    fr_const = astro.run_field_dependent(
        img,
        sigma_const,
        regul=args.regul,
        n_patch=n_patch,
        overlap=args.overlap,
        max_spikes=args.max_spikes,
    )
    t_const = time.perf_counter() - t0
    resid_const = img - astro.field_model(fr_const, Ny, Nx)

    # 2) FoV: per-patch σ, same patching.
    t0 = time.perf_counter()
    fr_fov = astro.run_field_dependent(
        img,
        sigma_fov,
        regul=args.regul,
        n_patch=n_patch,
        overlap=args.overlap,
        max_spikes=args.max_spikes,
    )
    t_fov = time.perf_counter() - t0
    resid_fov = img - astro.field_model(fr_fov, Ny, Nx)

    # 3) reference: full-frame single σ (no patching).
    sig_norm = astro.sigma_px_to_norm(sig_center, Nx)
    run = sfw.create_runner(
        Ny, Nx, 0.0, 1.0, sig_norm, backend="cpp", max_spikes=args.max_spikes
    )
    t0 = time.perf_counter()
    res_full = run(img, args.regul)
    t_full = time.perf_counter() - t0
    a_full = np.asarray(res_full.a).reshape(-1)
    x_full = np.asarray(res_full.x).reshape(-1, 2)
    resid_full = img - astro.gaussian_forward(a_full, x_full, Ny, Nx, sigma=sig_norm)

    print("\n=== non-FoV vs FoV (same patching) + full-frame reference ===")
    hdr = f"{'method':<28}{'σ(px)':>12}{'runtime(s)':>12}{'clumps':>9}{'resid RMS':>12}"
    print(hdr)
    print(
        f"{'non-FoV (const σ, patched)':<28}{sig_center:>12.3f}"
        f"{t_const:>12.2f}{fr_const.n_spikes:>9}{_rms(resid_const):>12.4g}"
    )
    print(
        f"{'FoV (per-patch σ, patched)':<28}{f'{sg.min():.3f}-{sg.max():.3f}':>12}"
        f"{t_fov:>12.2f}{fr_fov.n_spikes:>9}{_rms(resid_fov):>12.4g}"
    )
    print(
        f"{'full-frame (const σ, ref)':<28}{sig_center:>12.3f}"
        f"{t_full:>12.2f}{res_full.n_spikes:>9}{_rms(resid_full):>12.4g}"
    )
    print(f"\n[i] σ-map preprocessing (one-off): {t_map:.1f}s")
    dn = fr_fov.n_spikes - fr_const.n_spikes
    print(
        f"[i] FoV vs non-FoV: Δclumps={dn:+d}, "
        f"Δresid RMS={_rms(resid_fov) - _rms(resid_const):+.3g}, "
        f"runtime ×{t_fov / max(t_const, 1e-9):.2f}"
    )

    # Figure.
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes[0, 0].imshow(img, cmap="hot", origin="lower")
    axes[0, 0].scatter(
        fr_const.x[:, 1], fr_const.x[:, 0], marker="+", c="cyan", s=fr_const.a * 50
    )
    axes[0, 0].set_title(f"non-FoV ({fr_const.n_spikes} clumps)")
    axes[0, 1].imshow(img, cmap="hot", origin="lower")
    axes[0, 1].scatter(
        fr_fov.x[:, 1], fr_fov.x[:, 0], marker="+", c="lime", s=fr_fov.a * 50
    )
    axes[0, 1].set_title(f"FoV ({fr_fov.n_spikes} clumps)")
    im = axes[0, 2].imshow(sg, cmap="viridis", origin="lower")
    axes[0, 2].set_title("σ across field (px)")
    fig.colorbar(im, ax=axes[0, 2])
    vmax = max(np.abs(resid_const).max(), np.abs(resid_fov).max())
    for ax, r, t in (
        (axes[1, 0], resid_const, f"non-FoV residual (RMS={_rms(resid_const):.3g})"),
        (axes[1, 1], resid_fov, f"FoV residual (RMS={_rms(resid_fov):.3g})"),
    ):
        im = ax.imshow(r, cmap="seismic", origin="lower", vmin=-vmax, vmax=vmax)
        ax.set_title(t)
        fig.colorbar(im, ax=ax)
    axes[1, 2].imshow(resid_const - resid_fov, cmap="seismic", origin="lower")
    axes[1, 2].set_title("residual difference (non-FoV − FoV)")
    fig.tight_layout()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=120)
    print(f"\n[+] Saved figure -> {args.out}")


if __name__ == "__main__":
    main()
