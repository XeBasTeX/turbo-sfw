"""Quickstart: SFW reconstruction on one frame of the EPFL SMLM benchmark,
plus a self-contained rectangular-frame demo (no download required).

Run from the repo root:

    python main.py

The SMLM quickstart requires the benchmark stack at data_smlm/real_data_smlm.tif.
Download it from https://srm.epfl.ch/DatasetDetails?id=14 (EPFL SMLM challenge,
"experimental" dataset — the one with 100 nm pixels and σ ≈ 128 nm PSF). If the
stack is absent the quickstart is skipped; the rectangular demo still runs.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import sfw
from sfw import astro, estimate_background, render

STACK_PATH = Path("data_smlm/real_data_smlm.tif")
FRAME_IDX = 0  # change to any frame index


def smlm_quickstart() -> None:
    """SFW on one frame of the EPFL SMLM benchmark (square 128×128)."""
    if not STACK_PATH.exists():
        print(
            f"Skipping SMLM quickstart — {STACK_PATH} not found.\n"
            "Download the EPFL SMLM challenge 'experimental' stack from\n"
            "  https://srm.epfl.ch/DatasetDetails?id=14\n"
            "and place real_data_smlm.tif under data_smlm/ to run it."
        )
        return

    import tifffile

    stack = tifffile.imread(STACK_PATH).astype(np.float64)
    stack /= stack.max()  # normalize to [0, 1]

    frame = stack[FRAME_IDX]
    Ny, Nx = frame.shape
    print(f"Stack shape: {stack.shape}  — using frame {FRAME_IDX} ({Ny}×{Nx} px)")

    # Background subtraction and regularization.
    bg = estimate_background(frame)
    frame_sub = frame - bg.level
    regul = sfw.DEFAULT_LAMBDA_SCALE * bg.noise_std
    print(
        f"Background: level={bg.level:.4f}, noise_std={bg.noise_std:.4f}, λ={regul:.2e}"
    )

    # PSF width (EPFL benchmark: pixel = 100 nm, PSF σ ≈ 128 nm).
    PIXEL_NM = 100.0
    SIGMA_NM = 127.7
    psf = sfw.GaussianPSF(sigma_px=SIGMA_NM / PIXEL_NM)
    print(f"PSF sigma: {psf.sigma_px:.3f} px  ({SIGMA_NM:.1f} nm)")

    # Unit grid: positions come back in [0, 1] along the columns.
    grid = sfw.Grid.unit(Nx)
    run = sfw.create_runner(grid, psf, backend="cpp")  # or "ceres"

    result = run(frame_sub, regul=regul)
    print(
        f"Found {result.n_spikes} molecules  "
        f"stop_reason={result.stop_reason} max_eta={result.max_eta:.3f}"
        f"  runtime={result.runtime:.2f} s"
    )

    # Render a super-resolved image, sharper than the acquisition PSF.
    img = render.splat(result, sigma_px=psf.sigma_px / 4, upsample=4)
    print(f"Super-resolved image: {img.shape}")

    # [row, col] source pixels, for overlaying on the frame.
    rows, cols = result.to_pixels().T

    _, axes = plt.subplots(1, 2, figsize=(11, 5))
    axes[0].imshow(frame, cmap="gray", origin="upper")
    axes[0].scatter(cols, rows, s=10, c="r", linewidths=0)
    axes[0].set_title(f"Acquisition + {result.n_spikes} detected molecules")
    axes[0].axis("off")
    axes[1].imshow(img, cmap="hot", origin="upper")
    axes[1].set_title("Super-resolved render")
    axes[1].axis("off")
    plt.tight_layout()
    out = Path("fig/reconstruction.png")
    out.parent.mkdir(exist_ok=True)
    plt.savefig(out, dpi=150)
    print(f"Saved {out}")


def rectangular_demo() -> None:
    """SFW on a synthetic non-square frame (Ny ≠ Nx), no download required.

    For a rectangular frame the row (y) domain spans [0, Ny/Nx] while the column
    (x) domain spans [0, 1] (isotropic pixel pitch). Positions must therefore be
    converted to pixels per-axis (render.measure_to_pixels) — a bare *Ny squashes
    one axis and looks like a transpose.
    """
    print("\n--- Rectangular frame (synthetic) ---")
    Ny, Nx = 128, 256
    grid = sfw.Grid.unit(Nx)
    psf = sfw.GaussianPSF(1.5)

    # Ground-truth spikes in PIXEL coords (deliberately asymmetric: col can run
    # up to 255 while row stops at 127, so a transpose would be obvious).
    gt_px = np.array(
        [[30.0, 200.0], [90.0, 50.0], [64.0, 128.0], [20.0, 240.0], [110.0, 20.0]]
    )
    gt_dom = grid.from_pixels(gt_px, (Ny, Nx))
    amps = np.ones(len(gt_px))
    sigma = grid.sigma_from_px(psf.sigma_px, Nx)
    acquis = astro.gaussian_forward(amps, gt_dom, Ny, Nx, grid=grid, sigma=sigma)

    run = sfw.create_runner(grid, psf, max_iter=32)
    result = run(acquis, regul=1e-3)
    # Drop the occasional near-zero atom SFW leaves on the flat amplitude ridge.
    keep = result.a > 1e-2 * result.a.max()
    rec_px = result.to_pixels()[keep]
    rows, cols = rec_px.T
    print(f"Recovered {keep.sum()} spikes (ground truth: {len(gt_px)})")

    # Match each recovered spike to the nearest ground-truth pixel and report error.
    for gr, gc in gt_px:
        d = np.hypot(rec_px[:, 0] - gr, rec_px[:, 1] - gc)
        k = int(np.argmin(d))
        print(
            f"  GT (row={gr:5.1f}, col={gc:5.1f})  →  "
            f"recovered (row={rec_px[k, 0]:6.2f}, col={rec_px[k, 1]:6.2f})  "
            f"err={d[k]:.2f} px"
        )

    img = render.splat(result, sigma_px=psf.sigma_px / 2, upsample=4)
    _, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].imshow(acquis, cmap="gray", origin="upper")
    axes[0].scatter(cols, rows, s=30, c="r", marker="+")
    axes[0].set_title(f"Synthetic {Ny}×{Nx} acquisition + recovered")
    axes[0].axis("off")
    axes[1].imshow(img, cmap="hot", origin="upper")
    axes[1].set_title("Super-resolved render")
    axes[1].axis("off")
    plt.tight_layout()
    out = Path("fig/reconstruction_rect.png")
    out.parent.mkdir(exist_ok=True)
    plt.savefig(out, dpi=150)
    print(f"Saved {out}")


if __name__ == "__main__":
    smlm_quickstart()
    rectangular_demo()
    plt.show()
