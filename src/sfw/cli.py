"""``sfw-reconstruct`` — batch SMLM reconstruction from a TIFF stack.

Usage::

    sfw-reconstruct stack.tif --output out.npz
    sfw-reconstruct stack.tif --output out.npz --backend jax --n-frames 100

Defaults to the C++ (cppoptlib) backend. The output ``.npz`` contains:

    a         (M,)   amplitudes (concatenated over frames)
    x         (M,2)  positions (in [gauche, droit])
    frame_idx (M,)   per-spike source frame index
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from sfw.background import estimate_background
from sfw.psf import estimate_psf_sigma


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="sfw-reconstruct",
        description="Sliding Frank-Wolfe SMLM reconstruction from a TIFF stack.",
    )
    p.add_argument("input", type=Path, help="Input TIFF stack (frames, H, W).")
    p.add_argument("--output", "-o", type=Path, required=True, help="Output .npz path.")
    p.add_argument(
        "--sigma",
        type=float,
        default=None,
        help="PSF sigma (normalised, in [gauche,droit] units). "
        "If omitted, estimated from the first 10 frames via estimate_psf_sigma.",
    )
    p.add_argument(
        "--gauche", type=float, default=0.0, help="Left domain bound (default 0.0)."
    )
    p.add_argument(
        "--droit", type=float, default=1.0, help="Right domain bound (default 1.0)."
    )
    p.add_argument(
        "--lambda-scale",
        type=float,
        default=1e-4,
        help="Regularisation = lambda_scale * per-frame noise_std (default 1e-4).",
    )
    p.add_argument(
        "--max-spikes",
        type=int,
        default=160,
        help="Maximum spikes per frame (SFW outer iterations, default 160).",
    )
    p.add_argument(
        "--backend",
        choices=("cpp", "ceres", "jax", "torch"),
        default="cpp",
        help="Solver backend (default cpp).",
    )
    p.add_argument(
        "--n-frames",
        type=int,
        default=None,
        help="Limit reconstruction to the first N frames (default: all).",
    )
    p.add_argument(
        "--n-threads",
        type=int,
        default=0,
        help="Threads for cpp/ceres batch runner (0 = hardware concurrency).",
    )
    p.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Optional checkpoint directory (jax/torch backends only).",
    )
    return p


def _load_stack(path: Path) -> np.ndarray:
    import tifffile

    stack = tifffile.imread(str(path)).astype(np.float32)
    if stack.ndim == 2:
        stack = stack[None]
    elif stack.ndim != 3:
        raise ValueError(f"Expected 2D or 3D TIFF, got shape {stack.shape}")
    return stack


def _per_frame_reguls(frames: np.ndarray, lambda_scale: float) -> np.ndarray:
    reguls = np.empty(len(frames), dtype=np.float64)
    for i, frame in enumerate(frames):
        bg = estimate_background(frame)
        reguls[i] = lambda_scale * float(bg.noise_std)
    return reguls


def _resolve_sigma(stack: np.ndarray, sigma_arg: float | None) -> float:
    if sigma_arg is not None:
        return float(sigma_arg)
    # Pixel pitch is isotropic: the column (x) axis defines the normalisation,
    # so we normalise pixel σ by Nx. The row axis inherits the same pitch.
    Nx = stack.shape[2]
    sigma_px = estimate_psf_sigma(list(stack[: min(10, len(stack))]))
    if sigma_px is None:
        raise SystemExit(
            "ERROR: could not estimate PSF sigma from data. Pass --sigma explicitly."
        )
    return float(sigma_px) / Nx


def _run_cpp(frames, reguls, *, backend, sigma, gauche, droit, max_spikes, n_threads):
    if backend == "cpp":
        from sfw import _cpp_sfw as ext
    else:
        from sfw import _cpp_sfw_ceres as ext
    results = ext.run_sfw_batch(
        frames.astype(np.float64),
        reguls.astype(np.float64),
        max_spikes,
        gauche,
        droit,
        sigma,
        n_threads=n_threads,
    )
    return [(np.asarray(r.a), np.asarray(r.x)) for r in results]


def _run_jax(frames, *, lambda_scale, sigma, gauche, droit, max_spikes, checkpoint_dir):
    from sfw.runners import run_jax_parallel

    Ny = frames.shape[1]
    Nx = frames.shape[2]
    results = run_jax_parallel(
        list(frames),
        gauche,
        droit,
        Ny,
        Nx,
        sigma,
        lambda_scale,
        max_spikes,
        checkpoint_dir=checkpoint_dir,
    )
    return [(np.asarray(r.a), np.asarray(r.x)) if r else (None, None) for r in results]


def _run_torch(
    frames, *, lambda_scale, sigma, gauche, droit, max_spikes, checkpoint_dir
):
    from sfw.runners import run_cpu

    N_ech = frames.shape[1]
    results = run_cpu(
        list(frames),
        gauche,
        droit,
        N_ech,
        sigma,
        lambda_scale,
        max_spikes,
        checkpoint_dir=checkpoint_dir,
    )
    return [(np.asarray(r.a), np.asarray(r.x)) if r else (None, None) for r in results]


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if not args.input.exists():
        print(f"ERROR: input file not found: {args.input}", file=sys.stderr)
        return 2

    print(f"[+] Loading {args.input}")
    stack = _load_stack(args.input)
    stack /= max(stack.max(), 1e-12)
    if args.n_frames is not None:
        stack = stack[: args.n_frames]
    print(f"    {len(stack)} frames, {stack.shape[1]}x{stack.shape[2]}")

    sigma = _resolve_sigma(stack, args.sigma)
    print(f"[+] Sigma = {sigma:.4f} (normalised)")

    print("[+] Estimating per-frame background / noise")
    reguls = _per_frame_reguls(stack, args.lambda_scale)
    print(
        f"    lambda range: [{reguls.min():.2e}, {reguls.max():.2e}]"
        f"  mean = {reguls.mean():.2e}"
    )

    print(f"[+] Reconstructing with backend = {args.backend}")
    t0 = time.time()
    if args.backend in ("cpp", "ceres"):
        per_frame = _run_cpp(
            stack,
            reguls,
            backend=args.backend,
            sigma=sigma,
            gauche=args.gauche,
            droit=args.droit,
            max_spikes=args.max_spikes,
            n_threads=args.n_threads,
        )
    elif args.backend == "jax":
        per_frame = _run_jax(
            stack,
            lambda_scale=args.lambda_scale,
            sigma=sigma,
            gauche=args.gauche,
            droit=args.droit,
            max_spikes=args.max_spikes,
            checkpoint_dir=args.checkpoint_dir,
        )
    else:
        per_frame = _run_torch(
            stack,
            lambda_scale=args.lambda_scale,
            sigma=sigma,
            gauche=args.gauche,
            droit=args.droit,
            max_spikes=args.max_spikes,
            checkpoint_dir=args.checkpoint_dir,
        )
    elapsed = time.time() - t0
    print(f"[+] Reconstruction done in {elapsed:.1f} s")

    a_chunks: list[np.ndarray] = []
    x_chunks: list[np.ndarray] = []
    idx_chunks: list[np.ndarray] = []
    for i, (a, x) in enumerate(per_frame):
        if a is None or len(a) == 0:
            continue
        a32 = a.astype(np.float32).reshape(-1)
        x32 = x.astype(np.float32).reshape(-1, 2)
        a_chunks.append(a32)
        x_chunks.append(x32)
        idx_chunks.append(np.full(len(a32), i, dtype=np.int32))

    if a_chunks:
        a_out = np.concatenate(a_chunks)
        x_out = np.concatenate(x_chunks)
        idx_out = np.concatenate(idx_chunks)
    else:
        a_out = np.empty(0, dtype=np.float32)
        x_out = np.empty((0, 2), dtype=np.float32)
        idx_out = np.empty(0, dtype=np.int32)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, a=a_out, x=x_out, frame_idx=idx_out)
    print(f"[+] Wrote {args.output}  ({len(a_out)} total spikes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
