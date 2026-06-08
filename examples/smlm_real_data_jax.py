# -*- coding: utf-8 -*-
"""
Real-data SMLM reconstruction via Sliding Frank-Wolfe — JAX backend.

Identical to smlm_real_data.py except the per-frame reconstruction uses
``sfw.runners.run_jax``: the static SFW is compiled once (lax.while_loop +
optax L-BFGS) and the resulting XLA kernel is reused for every frame.
Checkpoints are stored in a separate directory (checkpoints_jax/) so the
two scripts can coexist without overwriting each other's results.
"""

__saveFig__ = True
__savePickle__ = False
__saveMeasure__ = True
__loadMeasure__ = True  # Set True to skip reconstruction and load saved measure

import os
import time
from pathlib import Path

# Must be set before JAX is imported so XLA sees the virtual CPU device count.
if "XLA_FLAGS" not in os.environ:
    _n_cpu = os.cpu_count() or 1
    os.environ["XLA_FLAGS"] = f"--xla_force_host_platform_device_count={_n_cpu}"

import jax
import numpy as np
import torch
from skimage import io

from sfw import torch_sfw as cudavenant
from sfw.psf import check_sigma, estimate_psf_sigma
from sfw.runners import FrameResult, run_jax_parallel

CKPT_DIR = Path("checkpoints")
MEASURE_PATH = Path("reconstructions/smlm_jax_measure.npz")

if __name__ == "__main__":
    # Run from the repo root so mdpi_smlm/ and reconstructions/ resolve.
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    tic = time.time()

    print(
        f"[JAX] backend={jax.default_backend()}"
        f"  devices={jax.devices()}"
        f"  cpu_devices={jax.devices('cpu')}"
    )

    CKPT_DIR.mkdir(exist_ok=True)

    # Load and normalise
    stream = io.imread("mdpi_smlm/real_data_smlm.tif")
    pile = np.array(stream, dtype="float32")
    pile /= pile.max()

    N_stack = 500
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

    lambda_scale = 1e-4
    iteration = 160  # max spikes per frame (= max_spikes in JAX static buffer)
    q = 2**7
    # Rendering sigma for the super-resolved image.
    # Smaller than the acquisition PSF for a sharper super-resolution look.
    # Set to ~ localization precision (typically PSF_sigma / 4–8).
    render_sigma = SIGMA / 7

    if __loadMeasure__ and MEASURE_PATH.exists():
        print(f"[+] Loading saved measure from {MEASURE_PATH}")
        data = np.load(MEASURE_PATH)
        all_a = data["a"]
        all_x = data["x"]
        m_ax = cudavenant.Mesure2D(torch.from_numpy(all_a), torch.from_numpy(all_x))
        results = None
    else:
        frames = list(pile[:N_stack])
        n_cached = sum(
            1 for i in range(N_stack) if (CKPT_DIR / f"frame_{i:04d}.npz").exists()
        )
        print(f"[+] Processing {N_stack} frames ({n_cached} cached in {CKPT_DIR})")

        results = run_jax_parallel(
            frames,
            X_GAUCHE,
            X_DROIT,
            N_ECH,
            N_ECH,
            SIGMA,
            lambda_scale,
            iteration,
            checkpoint_dir=None,  # TODO remove when publishing package
        )

        # Diagnostics summary
        processed: list[FrameResult] = [r for r in results if r is not None]
        if processed:
            spikes = [r.n_spikes for r in processed]
            lambdas = [r.lambda_used for r in processed]
            runtimes = [r.runtime for r in processed]
            max_etas = [r.max_eta for r in processed]
            n_converged = sum(1 for e in max_etas if e < 1.0)
            print(
                f"\n=== Reconstruction summary ({len(processed)}/{N_stack} frames) ==="
            )
            print(
                f"  Spikes/frame : {np.mean(spikes):.1f} +/- {np.std(spikes):.1f}"
                f"  (min {min(spikes)}, max {max(spikes)})"
            )
            print(f"  Lambda used  : {np.mean(lambdas):.2e} +/- {np.std(lambdas):.2e}")
            print(
                f"  Runtime/frame: {np.mean(runtimes):.2f} +/- {np.std(runtimes):.2f} s"
            )
            print(
                f"  Converged    : {n_converged}/{len(processed)} frames"
                f"  (max |eta| < 1)  --  mean final |eta| = {np.mean(max_etas):.3f}"
            )

        # Accumulate all per-frame measures
        valid = [r for r in processed if r.n_spikes > 0]
        if valid:
            all_a = np.concatenate([r.a for r in valid])
            all_x = np.concatenate([r.x for r in valid])
            m_ax = cudavenant.Mesure2D(torch.from_numpy(all_a), torch.from_numpy(all_x))
        else:
            all_a = np.empty(0, dtype=np.float32)
            all_x = np.empty((0, 2), dtype=np.float32)
            m_ax = cudavenant.Mesure2D()

    print(f"[+] Done — {m_ax.N} Diracs total")

    if __saveMeasure__ and m_ax.N > 0:
        MEASURE_PATH.parent.mkdir(exist_ok=True)
        np.savez(MEASURE_PATH, a=m_ax.a.cpu().numpy(), x=m_ax.x.cpu().numpy())
        print(f"[+] Measure saved to {MEASURE_PATH}")

    if __savePickle__:
        import pickle

        with open("pickle/real_data_smlm_x_jax.pkl", "wb") as f:
            pickle.dump(m_ax.x, f, pickle.HIGHEST_PROTOCOL)

    domain = cudavenant.Domain2D(X_GAUCHE, X_DROIT, N_ECH, SIGMA)
    mean_frame = torch.from_numpy(pile[:N_stack].mean(axis=0))

    if __saveFig__:
        super_domain = cudavenant.Domain2D(X_GAUCHE, X_DROIT, N_ECH * q, render_sigma)
        m_ax.export(super_domain, title="simulated_data_smlm_jax")

    m_ax.show(
        domain,
        mean_frame,
        title=f"All frames ({N_stack}) - Diracs over temporal mean [JAX]",
    )

    if results is not None and results[0] is not None and results[0].n_spikes > 0:
        m_frame0 = cudavenant.Mesure2D(
            torch.from_numpy(results[0].a),
            torch.from_numpy(results[0].x),
        )
        m_frame0.show(
            domain,
            torch.from_numpy(pile[0]),
            title="Frame 0 - reconstruction check [JAX]",
        )

    print(f"[+] Elapsed: {time.time() - tic:.1f} s")
