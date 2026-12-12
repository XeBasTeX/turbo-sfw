"""``sfw-reconstruct``: batch SMLM reconstruction from a TIFF stack.

Usage::

    sfw-reconstruct stack.tif --output out.npz
    sfw-reconstruct stack.tif --output out.npz --backend ceres --n-frames 100

Each frame is background-subtracted before solving (see :mod:`sfw.pipeline`).
Defaults to the C++ (cppoptlib) backend. The output ``.npz`` contains:

    a         (M,)   amplitudes, in the units of the input stack
    x         (M,2)  [y, x] positions, in the grid units set by --origin/--pitch
    pixels    (M,2)  [row, col] positions in source pixels
    frame_idx (M,)   index of the frame each detection comes from
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from sfw.grid import Grid
from sfw.pipeline import DEFAULT_LAMBDA_SCALE, reconstruct_stack
from sfw.psf import GaussianPSF, PSFLike, estimate_psf_sigma
from sfw.solver import DEFAULT_MAX_ITER


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="sfw-reconstruct",
        description="Sliding Frank-Wolfe SMLM reconstruction from a TIFF stack.",
    )
    p.add_argument("input", type=Path, help="Input TIFF stack (frames, H, W).")
    p.add_argument("--output", "-o", type=Path, required=True, help="Output .npz path.")
    sigma = p.add_mutually_exclusive_group()
    sigma.add_argument(
        "--sigma-px",
        type=float,
        default=None,
        help="PSF sigma in source pixels. If neither this nor --sigma is given, "
        "it is estimated from the first 10 frames.",
    )
    sigma.add_argument(
        "--sigma",
        type=float,
        default=None,
        help="PSF sigma in grid units (see --origin/--pitch).",
    )
    p.add_argument(
        "--origin",
        type=float,
        default=0.0,
        help="Physical coordinate of pixel 0 on both axes (default 0.0).",
    )
    p.add_argument(
        "--pitch",
        type=float,
        default=None,
        help="Physical units per pixel (e.g. nm/px). Default: 1/(Nx-1), i.e. the "
        "normalised [0,1] domain.",
    )
    # Deprecated aliases for --origin/--pitch; hidden from --help.
    p.add_argument("--gauche", type=float, default=None, help=argparse.SUPPRESS)
    p.add_argument("--droit", type=float, default=None, help=argparse.SUPPRESS)
    p.add_argument(
        "--lambda-scale",
        type=float,
        default=DEFAULT_LAMBDA_SCALE,
        help="Regularisation = lambda_scale * per-frame noise_std "
        f"(default {DEFAULT_LAMBDA_SCALE:g}). Raise it for fewer false detections, "
        "lower it to catch dimmer molecules.",
    )
    p.add_argument(
        "--max-iter",
        type=int,
        default=None,
        help="Cap on SFW iterations, and so on detections, per frame "
        f"(default {DEFAULT_MAX_ITER}).",
    )
    # Deprecated alias of --max-iter; hidden from --help.
    p.add_argument("--max-spikes", type=int, default=None, help=argparse.SUPPRESS)
    p.add_argument(
        "--backend",
        choices=("cpp", "ceres"),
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
        help="Threads for the cpp/ceres batch runner (0 = hardware concurrency).",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Frames materialised per reconstruction batch (default: 32).",
    )
    return p


def _load_stack(path: Path) -> np.ndarray:
    import tifffile

    try:
        stack = tifffile.memmap(str(path))
    except (OSError, ValueError, tifffile.TiffFileError):
        stack = tifffile.imread(str(path))
    if stack.ndim == 2:
        stack = stack[None]
    elif stack.ndim != 3:
        raise ValueError(f"Expected 2D or 3D TIFF, got shape {stack.shape}")
    return stack


def _resolve_grid(stack: np.ndarray, args: argparse.Namespace) -> Grid:
    """Build the Grid from --origin/--pitch, or the deprecated --gauche/--droit."""
    Nx = stack.shape[2]
    if args.gauche is not None or args.droit is not None:
        if args.pitch is not None:
            raise SystemExit("ERROR: --pitch conflicts with --gauche/--droit.")
        print(
            "[!] --gauche/--droit are deprecated; use --origin/--pitch",
            file=sys.stderr,
        )
        gauche = 0.0 if args.gauche is None else args.gauche
        droit = 1.0 if args.droit is None else args.droit
        return Grid.from_bounds(gauche, droit, Nx)
    if args.pitch is None:
        return Grid.from_bounds(args.origin, args.origin + 1.0, Nx)
    return Grid(origin=args.origin, pitch=args.pitch)


def _resolve_psf(frames: np.ndarray, args: argparse.Namespace) -> PSFLike:
    """The PSF from --sigma-px / --sigma, or estimated from ``frames``."""
    if args.sigma is not None:
        return float(args.sigma)
    if args.sigma_px is not None:
        return GaussianPSF(args.sigma_px)
    sigma_px = estimate_psf_sigma(frames[: min(10, len(frames))])
    if sigma_px is None:
        raise SystemExit(
            "ERROR: could not estimate PSF sigma from data. Pass --sigma-px explicitly."
        )
    return GaussianPSF(sigma_px)


def _resolve_max_iter(args: argparse.Namespace) -> int:
    if args.max_spikes is not None:
        if args.max_iter is not None:
            raise SystemExit("ERROR: --max-spikes is an alias of --max-iter; pass one.")
        print("[!] --max-spikes is deprecated; use --max-iter", file=sys.stderr)
        return args.max_spikes
    return DEFAULT_MAX_ITER if args.max_iter is None else args.max_iter


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if not args.input.exists():
        print(f"ERROR: input file not found: {args.input}", file=sys.stderr)
        return 2

    print(f"[+] Loading {args.input}")
    stack = _load_stack(args.input)
    if args.n_frames is not None:
        if args.n_frames <= 0:
            raise SystemExit("ERROR: --n-frames must be > 0.")
        stack = stack[: args.n_frames]
    if len(stack) == 0:
        raise SystemExit("ERROR: input contains no frames after --n-frames selection.")
    if args.batch_size <= 0:
        raise SystemExit("ERROR: --batch-size must be > 0.")
    max_iter = _resolve_max_iter(args)
    if max_iter <= 0:
        raise SystemExit("ERROR: --max-iter must be > 0.")
    if args.n_threads < 0:
        raise SystemExit("ERROR: --n-threads must be >= 0.")
    scale = max(float(np.max(stack)), 1e-12)
    print(f"    {len(stack)} frames, {stack.shape[1]}x{stack.shape[2]}")

    grid = _resolve_grid(stack, args)
    sample = np.asarray(stack[: min(10, len(stack))], dtype=np.float32) / scale
    psf = _resolve_psf(sample, args)
    print(f"[+] Grid origin = {grid.origin:g}, pitch = {grid.pitch:g}")
    if isinstance(psf, GaussianPSF):
        print(f"[+] Sigma = {psf.sigma_px:.3f} px")
    else:
        print(f"[+] Sigma = {psf:.4g} (grid units)")

    print(
        f"[+] Reconstructing with backend = {args.backend} "
        f"in batches of {args.batch_size}"
    )
    t0 = time.time()
    rec = reconstruct_stack(
        stack,
        psf,
        grid=grid,
        lambda_scale=args.lambda_scale,
        max_iter=max_iter,
        backend=args.backend,
        n_threads=args.n_threads,
        batch_size=args.batch_size,
        scale=scale,
    )
    elapsed = time.time() - t0
    print(
        f"    lambda range: [{rec.reguls.min():.2e}, {rec.reguls.max():.2e}]"
        f"  mean = {rec.reguls.mean():.2e}"
    )
    print(f"[+] Reconstruction done in {elapsed:.1f} s")
    print(f"    frames by stop reason: {dict(rec.stop_reasons)}")
    capped = rec.stop_reasons["max_iter"]
    if capped:
        print(
            f"[!] {capped}/{len(stack)} frames reached --max-iter, so that limit "
            "rather than --lambda-scale decided their detections. Consider raising "
            "either one.",
            file=sys.stderr,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    a_out = rec.a.astype(np.float32)
    np.savez(
        args.output,
        a=a_out,
        x=rec.positions.astype(np.float32),
        pixels=rec.to_pixels().astype(np.float32),
        frame_idx=rec.frame_idx,
    )
    print(f"[+] Wrote {args.output}  ({len(a_out)} total spikes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
