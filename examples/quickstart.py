"""Quickstart: reconstruct a simulated SMLM stack end to end, no download needed.

Run:

    uv run python examples/quickstart.py
    uv run python examples/quickstart.py --epfl   # also one real EPFL frame

Steps:

1. simulate a camera stack (sub-pixel emitters, pedestal with a gradient, noise);
2. measure the PSF width on it with ``sfw.estimate_psf_sigma``;
3. reconstruct it with ``sfw.reconstruct_stack`` and check the stop reasons;
4. score the detections against the true positions;
5. write the localizations in nm to ``reconstructions/quickstart.csv``;
6. solve one frame by hand with ``sfw.prepare_frame`` and a runner;
7. save a figure to ``fig/quickstart.png``.

With ``--epfl``, the same single-frame steps run on frame 0 of the EPFL SMLM
challenge "experimental" stack, if ``data_smlm/real_data_smlm.tif`` exists
(https://srm.epfl.ch/DatasetDetails?id=14, 100 nm pixels, σ ≈ 128 nm).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import sfw

REPO_ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = REPO_ROOT / "fig"
OUT_DIR = REPO_ROOT / "reconstructions"
EPFL_STACK = REPO_ROOT / "data_smlm" / "real_data_smlm.tif"

PIXEL_NM = 100.0  # camera pixel size of the simulation
TRUE_SIGMA_PX = 1.3  # PSF standard deviation, in pixels
SHAPE = (64, 64)  # (Ny, Nx): both even
N_FRAMES = 20
EMITTERS_PER_FRAME = 12
PHOTONS = 1500.0  # integrated intensity of one emitter, in counts
READ_NOISE = 8.0  # counts
MATCH_RADIUS_PX = 1.0


def simulate_stack(
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """``(F, Ny, Nx)`` frames in counts, and each frame's true ``[row, col]``."""
    ny, nx = SHAPE
    yy, xx = np.mgrid[:ny, :nx].astype(np.float64)
    # A camera pedestal with an illumination gradient: what the background
    # step of reconstruct_stack removes.
    background = 200.0 + 40.0 * xx / nx + 20.0 * yy / ny
    frames, truth = [], []
    for _ in range(N_FRAMES):
        px = rng.uniform(3.0, [ny - 4.0, nx - 4.0], size=(EMITTERS_PER_FRAME, 2))
        clean = background.copy()
        for row, col in px:
            r2 = (yy - row) ** 2 + (xx - col) ** 2
            clean += (
                PHOTONS
                * np.exp(-r2 / (2 * TRUE_SIGMA_PX**2))
                / (2 * np.pi * TRUE_SIGMA_PX**2)
            )
        frames.append(clean + READ_NOISE * rng.standard_normal(SHAPE))
        truth.append(px)
    return np.stack(frames), truth


def score(found: np.ndarray, truth: np.ndarray) -> tuple[int, int, int, list[float]]:
    """Greedy one-to-one matching: ``(tp, fp, fn, errors in px)``."""
    if len(found) == 0 or len(truth) == 0:
        return 0, len(found), len(truth), []
    d = np.linalg.norm(found[:, None, :] - truth[None, :, :], axis=2)
    errors: list[float] = []
    while d.size and d.min() <= MATCH_RADIUS_PX:
        i, j = np.unravel_index(int(d.argmin()), d.shape)
        errors.append(float(d[i, j]))
        d[i, :] = np.inf
        d[:, j] = np.inf
    tp = len(errors)
    return tp, len(found) - tp, len(truth) - tp, errors


def write_csv(path: Path, rec: sfw.StackReconstruction) -> None:
    """One row per localization: frame, x and y in nm, amplitude in counts."""
    rows, cols = rec.to_pixels().T
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["frame", "x_nm", "y_nm", "amplitude"])
        for f, x, y, a in zip(
            rec.frame_idx, cols * PIXEL_NM, rows * PIXEL_NM, rec.a, strict=True
        ):
            writer.writerow([int(f), f"{x:.1f}", f"{y:.1f}", f"{a:.1f}"])


def stack_demo() -> None:
    rng = np.random.default_rng(0)
    stack, truth = simulate_stack(rng)
    print(f"Simulated stack: {stack.shape}, {EMITTERS_PER_FRAME} emitters per frame")

    # 2. PSF width, measured on isolated spots (None if there are none).
    sigma_px = sfw.estimate_psf_sigma(stack)
    if sigma_px is None:
        sigma_px = 1.5
        print("No isolated spots to measure the PSF on; assuming 1.5 px")
    print(f"PSF sigma: estimated {sigma_px:.2f} px (true {TRUE_SIGMA_PX} px)")
    psf = sfw.GaussianPSF(sigma_px)

    # 3. The whole pipeline: background removal, λ from the noise, solve.
    rec = sfw.reconstruct_stack(stack, psf)
    print(f"{len(rec.a)} localizations in {rec.n_frames} frames")
    print(f"  stop reasons: {dict(rec.stop_reasons)}")
    print(f"  λ per frame: {rec.reguls.min():.1f} to {rec.reguls.max():.1f} counts")

    # 4. Accuracy against the simulation.
    px = rec.to_pixels()
    tp = fp = fn = 0
    errors: list[float] = []
    for f, true_px in enumerate(truth):
        t, p, n, e = score(px[rec.frame_idx == f], true_px)
        tp, fp, fn, errors = tp + t, fp + p, fn + n, errors + e
    rmse_nm = PIXEL_NM * float(np.sqrt(np.mean(np.square(errors)))) if errors else 0.0
    print(
        f"  recall {tp / (tp + fn):.2f}, precision {tp / max(tp + fp, 1):.2f}, "
        f"RMSE {rmse_nm:.0f} nm (matched within {MATCH_RADIUS_PX:g} px)"
    )

    # 5. Localizations in nm.
    csv_path = OUT_DIR / "quickstart.csv"
    write_csv(csv_path, rec)
    print(f"Wrote {csv_path}")

    # 6. One frame by hand: the same background removal and λ as the stack.
    frame = stack[0]
    run = sfw.create_runner(sfw.Grid.unit(SHAPE[1]), psf)
    sub, lam = sfw.prepare_frame(frame, psf=psf)
    single = run(sub, lam)
    print(
        f"Frame 0 by hand: {single.n_spikes} sources, λ = {single.regul:.1f}, "
        f"stop_reason = {single.stop_reason!r}, converged = {single.converged}"
    )
    # The solver may place atoms just outside the frame; keep those inside.
    single = single.cropped()
    print(f"  {single.n_spikes} centred on the frame")
    # Letting the runner subtract the background and estimate λ itself:
    auto = run(frame).cropped()
    print(f"  automatic λ: {auto.regul:.1f} -> {auto.n_spikes} sources")

    # 7. Figure: one frame with its detections, and the super-resolved stack.
    _, axes = plt.subplots(1, 2, figsize=(11, 5))
    sfw.render.plot_overlay(single, acquis=frame, ax=axes[0], title="Frame 0")
    true_rows, true_cols = truth[0].T
    axes[0].scatter(true_cols, true_rows, s=40, facecolors="none", edgecolors="c")
    image = sfw.render.splat(rec, sigma_px=0.25, upsample=8).sum(axis=0)
    axes[1].imshow(image, cmap="hot")
    axes[1].set_title(f"Super-resolved, {rec.n_frames} frames")
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    FIG_DIR.mkdir(exist_ok=True)
    out = FIG_DIR / "quickstart.png"
    plt.savefig(out, dpi=150)
    print(f"Saved {out}")


def epfl_demo() -> None:
    """One frame of the EPFL experimental stack, with automatic λ."""
    if not EPFL_STACK.exists():
        print(f"\nSkipping the EPFL frame: {EPFL_STACK} not found.")
        return
    import tifffile

    frame = tifffile.imread(EPFL_STACK, key=0).astype(np.float64)
    psf = sfw.GaussianPSF(127.7 / 100.0)  # σ ≈ 128 nm on 100 nm pixels
    run = sfw.create_runner(sfw.Grid.unit(frame.shape[1]), psf, max_iter=400)
    rec = run(frame).cropped()
    print(
        f"\nEPFL frame 0 {frame.shape}: {rec.n_spikes} molecules, "
        f"λ = {rec.regul:.1f} counts, stop_reason = {rec.stop_reason!r}"
    )
    fig, ax = plt.subplots(figsize=(6, 6))
    sfw.render.plot_overlay(rec, acquis=frame, ax=ax, title="EPFL frame 0")
    ax.axis("off")
    out = FIG_DIR / "reconstruction.png"
    fig.savefig(out, dpi=150)
    print(f"Saved {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--epfl", action="store_true", help="also run a real frame")
    parser.add_argument("--show", action="store_true", help="open the figures")
    args = parser.parse_args()
    stack_demo()
    if args.epfl:
        epfl_demo()
    if args.show:
        plt.show()
