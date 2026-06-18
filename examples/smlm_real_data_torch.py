# -*- coding: utf-8 -*-
"""
Real-data SMLM reconstruction via Sliding Frank-Wolfe.

Uses GPU (sequential) if available, otherwise CPU multiprocessing.
Checkpoints are saved to CKPT_DIR after each frame; re-running resumes
from where it left off.  For benchmarking, run benchmark.py instead.
"""

__saveFig__ = True
__savePickle__ = False

import os
import time
from pathlib import Path

import numpy as np
import torch
from skimage import io

from sfw import torch_sfw
from sfw.psf import check_sigma, estimate_psf_sigma
from sfw.runners import FrameResult, run_cpu, run_gpu

CKPT_DIR = Path("checkpoints")

if __name__ == "__main__":
    # Run from the repo root so data_smlm/ and reconstructions/ resolve.
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    tic = time.time()

    CKPT_DIR.mkdir(exist_ok=True)

    # Load and normalise
    stream = io.imread("data_smlm/real_data_smlm.tif")
    pile = np.array(stream, dtype="float32")
    pile /= pile.max()

    N_stack = 200
    N_stack = min(N_stack, pile.shape[0])

    # Domain parameters
    N_ECH = pile.shape[1]
    X_GAUCHE, X_DROIT = 0, 1
    FWHM = 300.7 / 100 / N_ECH  # EPFL SMLM challenge ground truth: σ=127.7 nm
    SIGMA = FWHM / (2 * np.sqrt(2 * np.log(2)))

    # Empirical PSF sigma check
    print("[+] Estimating PSF sigma from data...")
    sigma_px = estimate_psf_sigma(list(pile))
    if sigma_px is not None:
        sigma_nm = sigma_px * 100.0
        fwhm_nm = sigma_nm * 2.355
        assumed_px = SIGMA * N_ECH
        assumed_nm = assumed_px * 100.0
        print(
            f"  Empirical sigma = {sigma_px:.2f} px  ({sigma_nm:.1f} nm)"
            f"  FWHM = {fwhm_nm:.1f} nm"
        )
        check_sigma(SIGMA, N_ECH)
        if abs(sigma_px - assumed_px) / assumed_px > 0.15:
            print(
                f"  [!] WARNING: empirical sigma ({sigma_px:.2f} px) differs from assumed"
                f" ({assumed_px:.2f} px) by > 15% — consider updating SIGMA"
            )
    else:
        print("  [!] Could not estimate PSF sigma (too few isolated spots found)")

    # lambda_scale is a multiplier: regul = lambda_scale * noise_std (per frame)
    lambda_scale = 8e-3
    iteration = 10  # max spikes per frame
    q = 2**4

    frames = list(pile[:N_stack])
    n_cached = sum(
        1 for i in range(N_stack) if (CKPT_DIR / f"frame_{i:04d}.npz").exists()
    )
    print(f"[+] Processing {N_stack} frames ({n_cached} cached in {CKPT_DIR})")

    if torch.cuda.is_available():
        torch_sfw.device = "cuda"
        results = run_gpu(
            frames,
            X_GAUCHE,
            X_DROIT,
            N_ECH,
            SIGMA,
            lambda_scale,
            iteration,
            checkpoint_dir=CKPT_DIR,
        )
    else:
        torch_sfw.device = "cpu"
        print(f"[+] CUDA not available, falling back to {os.cpu_count()} CPU workers")
        results = run_cpu(
            frames,
            X_GAUCHE,
            X_DROIT,
            N_ECH,
            SIGMA,
            lambda_scale,
            iteration,
            checkpoint_dir=CKPT_DIR,
        )

    # Diagnostics summary
    processed: list[FrameResult] = [r for r in results if r is not None]
    if processed:
        spikes = [r.n_spikes for r in processed]
        lambdas = [r.lambda_used for r in processed]
        runtimes = [r.runtime for r in processed]
        max_etas = [r.max_eta for r in processed]
        n_converged = sum(1 for e in max_etas if e < 1.0)
        print(f"\n=== Reconstruction summary ({len(processed)}/{N_stack} frames) ===")
        print(
            f"  Spikes/frame : {np.mean(spikes):.1f} ± {np.std(spikes):.1f}"
            f"  (min {min(spikes)}, max {max(spikes)})"
        )
        print(f"  Lambda used  : {np.mean(lambdas):.2e} ± {np.std(lambdas):.2e}")
        print(f"  Runtime/frame: {np.mean(runtimes):.2f} ± {np.std(runtimes):.2f} s")
        print(
            f"  Converged    : {n_converged}/{len(processed)} frames"
            f"  (max |eta| < 1)  --  mean final |eta| = {np.mean(max_etas):.3f}"
        )

    # Accumulate all per-frame measures
    valid = [r for r in processed if r.n_spikes > 0]
    if valid:
        all_a = np.concatenate([r.a for r in valid])
        all_x = np.concatenate([r.x for r in valid])
        m_ax = torch_sfw.Mesure2D(torch.from_numpy(all_a), torch.from_numpy(all_x))
    else:
        m_ax = torch_sfw.Mesure2D()

    print(f"[+] Done — {m_ax.N} Diracs total")

    if __savePickle__:
        import pickle

        with open("pickle/real_data_smlm_x.pkl", "wb") as f:
            pickle.dump(m_ax.x, f, pickle.HIGHEST_PROTOCOL)

    domain = torch_sfw.Domain2D(X_GAUCHE, X_DROIT, N_ECH, SIGMA)
    mean_frame = torch.from_numpy(pile[:N_stack].mean(axis=0))

    if __saveFig__:
        super_domain = torch_sfw.Domain2D(X_GAUCHE, X_DROIT, N_ECH * q, SIGMA / 5)
        m_ax.export(super_domain, title="simulated_data_smlm_torch")

    m_ax.show(
        domain, mean_frame, title=f"All frames ({N_stack}) - Diracs over temporal mean"
    )

    if results[0] is not None and results[0].n_spikes > 0:
        m_frame0 = torch_sfw.Mesure2D(
            torch.from_numpy(results[0].a),
            torch.from_numpy(results[0].x),
        )
        m_frame0.show(
            domain, torch.from_numpy(pile[0]), title="Frame 0 - reconstruction check"
        )

    print(f"[+] Elapsed: {time.time() - tic:.1f} s")
