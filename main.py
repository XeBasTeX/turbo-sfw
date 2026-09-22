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
    regul = 1e-4 * bg.noise_std
    print(
        f"Background: level={bg.level:.4f}, noise_std={bg.noise_std:.4f}, λ={regul:.2e}"
    )

    # PSF parameter (EPFL benchmark: pixel = 100 nm, PSF σ ≈ 128 nm). sigma is
    # expressed in normalized [0, 1] domain units (i.e., sigma_px / Nx).
    PIXEL_NM = 100.0
    SIGMA_NM = 127.7
    sigma = SIGMA_NM / PIXEL_NM / Nx  # ≈ 0.010 for a 128×128 frame
    print(f"PSF sigma: {sigma:.4f} normalized  ({SIGMA_NM:.1f} nm)")

    run = sfw.create_runner(
        sfw.Grid.unit(Nx),
        sigma,
        backend="cpp",  # "ceres" also works on macOS ARM
        max_spikes=160,
    )

    result = run(frame_sub, regul=regul)
    print(
        f"Found {result.n_spikes} molecules  "
        f"max_eta={result.max_eta:.3f} ({'converged' if result.max_eta < 1.0 else 'not converged'})"
        f"  runtime={result.runtime:.2f} s"
    )

    # result.x — flattened positions, reshape to (n_spikes, 2); columns are [y, x].
    positions = np.array(result.x).reshape(result.n_spikes, 2)
    amplitudes = np.array(result.a)

    # Render super-resolved image.
    render_sigma = sigma / 4  # sharper than acquisition PSF
    img = render.gaussian_image(
        amplitudes, positions, N=4 * Nx, sigma=render_sigma, N_y=4 * Ny
    )
    print(f"Super-resolved image: {img.shape}")

    # Convert positions to pixel coordinates with the (N-1)/range convention the
    # backend and renderer share (a bare *Nx / *Ny would mislocate the points).
    rows, cols = render.measure_to_pixels(positions, Ny, Nx)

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
    sigma = 1.5 / Nx  # ≈ 1.5 px PSF, in normalized (column-axis) units

    # Ground-truth spikes in PIXEL coords (deliberately asymmetric: col can run
    # up to 255 while row stops at 127, so a transpose would be obvious).
    gt_px = np.array(
        [[30.0, 200.0], [90.0, 50.0], [64.0, 128.0], [20.0, 240.0], [110.0, 20.0]]
    )
    # Pixel → domain units (inverse of measure_to_pixels with extent=(0,1)).
    range_y = Ny / Nx
    gt_dom = np.column_stack([gt_px[:, 0] * range_y / (Ny - 1), gt_px[:, 1] / (Nx - 1)])
    amps = np.ones(len(gt_px))

    acquis = astro.gaussian_forward(amps, gt_dom, Ny, Nx, sigma=sigma)

    run = sfw.create_runner(Ny, Nx, 0.0, 1.0, sigma=sigma, backend="cpp", max_spikes=32)
    result = run(acquis, regul=1e-3)
    amp = np.array(result.a)
    pos = np.array(result.x).reshape(-1, 2)
    # Drop the occasional near-zero atom SFW leaves on the flat amplitude ridge.
    keep = amp > 1e-2 * amp.max()
    amp, pos = amp[keep], pos[keep]
    rows, cols = render.measure_to_pixels(pos, Ny, Nx)
    print(f"Recovered {keep.sum()} spikes (ground truth: {len(gt_px)})")

    # Match each recovered spike to the nearest ground-truth pixel and report error.
    rec_px = np.column_stack([rows, cols])
    for gr, gc in gt_px:
        d = np.hypot(rec_px[:, 0] - gr, rec_px[:, 1] - gc)
        k = int(np.argmin(d))
        print(
            f"  GT (row={gr:5.1f}, col={gc:5.1f})  →  "
            f"recovered (row={rec_px[k, 0]:6.2f}, col={rec_px[k, 1]:6.2f})  "
            f"err={d[k]:.2f} px"
        )

    img = render.gaussian_image(amp, pos, N=4 * Nx, sigma=sigma / 2, N_y=4 * Ny)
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
