"""Quickstart: SFW reconstruction on one frame of the EPFL SMLM benchmark.

Run from the repo root:

    python main.py

Requires the benchmark stack at mdpi_smlm/real_data_smlm.tif.
Download it from https://srm.epfl.ch/DatasetDetails?id=14 (EPFL SMLM challenge,
"experimental" dataset — the one with 100 nm pixels and σ ≈ 128 nm PSF).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tifffile

import sfw
from sfw import estimate_background, render

# ---------------------------------------------------------------------------
# Load one frame
# ---------------------------------------------------------------------------
STACK_PATH = Path("mdpi_smlm/real_data_smlm.tif")
FRAME_IDX = 0  # change to any frame index

if not STACK_PATH.exists():
    raise FileNotFoundError(
        f"{STACK_PATH} not found.\n"
        "Download the EPFL SMLM challenge 'experimental' stack from:\n"
        "  https://srm.epfl.ch/DatasetDetails?id=14\n"
        "and place real_data_smlm.tif under mdpi_smlm/."
    )

stack = tifffile.imread(STACK_PATH).astype(np.float64)
stack /= stack.max()  # normalize to [0, 1]

frame = stack[FRAME_IDX]
Ny, Nx = frame.shape
print(f"Stack shape: {stack.shape}  — using frame {FRAME_IDX} ({Ny}×{Nx} px)")

# ---------------------------------------------------------------------------
# Background subtraction and regularization
# ---------------------------------------------------------------------------
bg = estimate_background(frame)
frame_sub = frame - bg.level
regul = 1e-4 * bg.noise_std
print(f"Background: level={bg.level:.4f}, noise_std={bg.noise_std:.4f}, λ={regul:.2e}")

# ---------------------------------------------------------------------------
# PSF parameter (EPFL benchmark: pixel = 100 nm, PSF σ ≈ 128 nm)
# ---------------------------------------------------------------------------
# sigma is expressed in normalized [0, 1] domain units (i.e., sigma_px / Nx).
PIXEL_NM = 100.0
SIGMA_NM = 127.7
sigma = SIGMA_NM / PIXEL_NM / Nx  # ≈ 0.010 for a 128×128 frame
print(f"PSF sigma: {sigma:.4f} normalized  ({SIGMA_NM:.1f} nm)")

# ---------------------------------------------------------------------------
# Reconstruction
# ---------------------------------------------------------------------------
run = sfw.create_runner(
    Ny=Ny, Nx=Nx,
    gauche=0.0, droit=1.0,
    sigma=sigma,
    backend="cpp",       # "ceres" also works on macOS ARM
    max_spikes=160,
)

result = run(frame_sub, regul=regul)
print(
    f"Found {result.n_spikes} molecules  "
    f"max_eta={result.max_eta:.3f} ({'converged' if result.max_eta < 1.0 else 'not converged'})"
    f"  runtime={result.runtime:.2f} s"
)

# result.a  — list of amplitudes (length n_spikes)
# result.x  — flattened positions, reshape to (n_spikes, 2); columns are [y, x]
positions = np.array(result.x).reshape(result.n_spikes, 2)  # (n_spikes, 2)
amplitudes = np.array(result.a)                              # (n_spikes,)

# ---------------------------------------------------------------------------
# Render super-resolved image
# ---------------------------------------------------------------------------
render_sigma = sigma / 4   # sharper than acquisition PSF
img = render.gaussian_image(amplitudes, positions, N=4 * Nx, sigma=render_sigma, N_y=4 * Ny)
print(f"Super-resolved image: {img.shape}")

# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 5))

axes[0].imshow(frame, cmap="gray", origin="upper")
axes[0].scatter(
    positions[:, 1] * Nx,  # x in pixels
    positions[:, 0] * Ny,  # y in pixels
    s=10, c="r", linewidths=0,
)
axes[0].set_title(f"Acquisition + {result.n_spikes} detected molecules")
axes[0].axis("off")

axes[1].imshow(img, cmap="hot", origin="upper")
axes[1].set_title("Super-resolved render")
axes[1].axis("off")

plt.tight_layout()
out = Path("reconstruction.png")
plt.savefig(out, dpi=150)
print(f"Saved {out}")
plt.show()
