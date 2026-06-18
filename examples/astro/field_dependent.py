# -*- coding: utf-8 -*-
"""Field-dependent (FoV-varying) PSF demo via a per-patch Gaussian σ.

JWST PSFs vary across the detector. We capture that *pragmatically* inside the
Gaussian-only forward model: sample the effective σ across the field with
``stpsf`` (:func:`sfw.astro.build_sigma_map`, backed by a
``scipy.RegularGridInterpolator``), then run SFW patch-by-patch with the local σ
(:func:`sfw.astro.run_field_dependent`). Compared against a single-σ run.

Requires the optional ``stpsf`` dependency; skips cleanly if it is missing.

Usage
-----
    STPSF_PATH=$PWD/../stpsf-data uv run python examples/astro/field_dependent.py

Note: a real pipeline maps image pixels to detector coordinates via the FITS
WCS. This demo simply spreads the crop linearly across a detector region
(``--det-region``) to illustrate the σ variation and the patched reconstruction.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sfw
from sfw import astro

_DATA = Path(__file__).resolve().parents[2].parent / "ops-astro/data"


def _even(n: int) -> int:
    return n if n % 2 == 0 else n - 1


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image", type=Path, default=_DATA / "large_cutout_nohdr.fits")
    p.add_argument("--filter", default="F444W")
    p.add_argument("--regul", type=float, default=8e-2)
    p.add_argument("--max-spikes", type=int, default=300)
    p.add_argument("--n-patch", type=int, nargs=2, default=[2, 2])
    p.add_argument("--overlap", type=int, default=16)
    p.add_argument(
        "--grid", type=int, nargs=2, default=[5, 5], help="σ-map sample grid"
    )
    p.add_argument(
        "--det-region",
        type=int,
        nargs=4,
        default=[0, 2048, 0, 2048],
        help="detector r0 r1 c0 c1 the crop is assumed to span",
    )
    p.add_argument(
        "--out", type=Path, default=Path("reconstructions/field_dependent.png")
    )
    args = p.parse_args()

    try:
        import stpsf  # noqa: F401
    except ImportError:
        print(
            "[!] stpsf not installed — this demo needs the field-dependent JWST "
            "PSF. Install with `uv pip install -e '.[astro]'` and set STPSF_PATH "
            "to the stpsf-data directory. Skipping."
        )
        return

    img = astro.load_fits_image(args.image, normalize=True)
    Ny, Nx = _even(img.shape[0]), _even(img.shape[1])
    img = img[:Ny, :Nx]
    print(f"[+] {args.image.name}: {Ny}x{Nx}")

    print(f"[+] Sampling σ over a {args.grid[0]}x{args.grid[1]} field grid (stpsf)...")
    sigma_map = astro.build_sigma_map(args.filter, grid=tuple(args.grid))
    sg = sigma_map.sigma_grid
    print(
        f"    σ across field: {sg.min():.3f}–{sg.max():.3f} px "
        f"(±{100 * (sg.max() - sg.min()) / sg.mean():.1f}% spread)"
    )

    # Map image pixel -> assumed detector position -> local σ (px).
    dr0, dr1, dc0, dc1 = args.det_region

    def sigma_px_fn(row, col):
        det_row = dr0 + (row / Ny) * (dr1 - dr0)
        det_col = dc0 + (col / Nx) * (dc1 - dc0)
        return float(sigma_map([[det_row, det_col]])[0])

    # Field-dependent (per-patch σ).
    fr = astro.run_field_dependent(
        img,
        sigma_px_fn,
        regul=args.regul,
        n_patch=tuple(args.n_patch),
        overlap=args.overlap,
        max_spikes=args.max_spikes,
    )
    print(
        f"[+] Field-dependent: {fr.n_spikes} clumps, "
        f"patch σ(px)={[f'{s:.2f}' for s in fr.patch_sigmas]}"
    )

    # Single global σ at the image centre, for comparison.
    sig_center_px = sigma_px_fn(Ny / 2, Nx / 2)
    sig_norm = astro.sigma_px_to_norm(sig_center_px, Nx)
    run = sfw.create_runner(
        Ny, Nx, 0.0, 1.0, sig_norm, backend="cpp", max_spikes=args.max_spikes
    )
    res = run(img, args.regul)
    print(f"[+] Single-σ ({sig_center_px:.2f} px): {res.n_spikes} clumps")

    # Plot. Field-dependent positions are in pixels; single-σ in [0,1].
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    im = axes[0].imshow(sg, cmap="viridis", origin="lower")
    axes[0].set_title("σ across detector field (px)")
    fig.colorbar(im, ax=axes[0])

    axes[1].imshow(img, cmap="hot", origin="lower")
    if fr.n_spikes:
        axes[1].scatter(fr.x[:, 1], fr.x[:, 0], marker="+", c="cyan", s=fr.a * 50)
    axes[1].set_title(f"Field-dependent σ ({fr.n_spikes} clumps)")

    sfw.render.plot_overlay(
        res.a,
        res.x,
        img,
        ax=axes[2],
        title=f"Single σ={sig_center_px:.2f}px ({res.n_spikes} clumps)",
    )
    fig.tight_layout()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=120)
    print(f"[+] Saved figure -> {args.out}")


if __name__ == "__main__":
    main()
