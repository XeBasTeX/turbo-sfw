"""``sfw-reconstruct`` — batch SMLM reconstruction from a TIFF stack.

Usage::

    sfw-reconstruct stack.tif --output out.npz
    sfw-reconstruct stack.tif --output out.npz --backend ceres --n-frames 100

Defaults to the C++ (cppoptlib) backend. The output ``.npz`` contains:

    a         (M,)   amplitudes (concatenated over frames)
    x         (M,2)  positions, in the grid units set by --origin/--pitch
    frame_idx (M,)   per-spike source frame index
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from sfw.background import estimate_background
from sfw.grid import Grid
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
        help="PSF sigma in grid units. If omitted, estimated from the first 10 "
        "frames via estimate_psf_sigma and converted with the grid pitch.",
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


def _per_frame_reguls(frames: np.ndarray, lambda_scale: float) -> np.ndarray:
    reguls = np.empty(len(frames), dtype=np.float64)
    for i, frame in enumerate(frames):
        bg = estimate_background(frame)
        reguls[i] = lambda_scale * float(bg.noise_std)
    return reguls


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


def _resolve_sigma(frames: np.ndarray, sigma_arg: float | None, grid: Grid) -> float:
    if sigma_arg is not None:
        return float(sigma_arg)
    sigma_px = estimate_psf_sigma(list(frames[: min(10, len(frames))]))
    if sigma_px is None:
        raise SystemExit(
            "ERROR: could not estimate PSF sigma from data. Pass --sigma explicitly."
        )
    return grid.sigma_from_px(sigma_px, frames.shape[2])


def _run_cpp(frames, reguls, *, backend, sigma, gauche, droit, max_spikes, n_threads):
    if backend == "cpp":
        from sfw import _cpp_sfw as ext
    else:
        from sfw import _cpp_sfw_ceres as ext
    # order="C": astype defaults to order="K", which preserves an F-ordered
    # stack; the extension would then have to copy it back to C order itself.
    results = ext.run_sfw_batch(
        frames.astype(np.float64, order="C"),
        reguls.astype(np.float64, order="C"),
        max_spikes,
        gauche,
        droit,
        sigma,
        n_threads=n_threads,
    )
    return [(np.asarray(r.a), np.asarray(r.x)) for r in results]


def _frame_batches(stack: np.ndarray, batch_size: int, scale: float):
    """Yield float32-normalised stack views in bounded frame batches."""
    for start in range(0, len(stack), batch_size):
        stop = min(start + batch_size, len(stack))
        yield start, np.asarray(stack[start:stop], dtype=np.float32) / scale


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if not args.input.exists():
        print(f"ERROR: input file not found: {args.input}", file=sys.stderr)
        return 2

    print(f"[+] Loading {args.input}")
    stack = _load_stack(args.input)
    if args.n_frames is not None:
        stack = stack[: args.n_frames]
    if len(stack) == 0:
        raise SystemExit("ERROR: input contains no frames after --n-frames selection.")
    if args.batch_size <= 0:
        raise SystemExit("ERROR: --batch-size must be > 0.")
    scale = max(float(np.max(stack)), 1e-12)
    print(f"    {len(stack)} frames, {stack.shape[1]}x{stack.shape[2]}")

    grid = _resolve_grid(stack, args)
    sigma_sample = np.asarray(stack[: min(10, len(stack))], dtype=np.float32) / scale
    sigma = _resolve_sigma(sigma_sample, args.sigma, grid)
    print(f"[+] Grid origin = {grid.origin:g}, pitch = {grid.pitch:g}")
    print(f"[+] Sigma = {sigma:.4f} (grid units)")

    print(
        f"[+] Reconstructing with backend = {args.backend} "
        f"in batches of {args.batch_size}"
    )
    t0 = time.time()
    a_chunks: list[np.ndarray] = []
    x_chunks: list[np.ndarray] = []
    idx_chunks: list[np.ndarray] = []
    regul_min = float("inf")
    regul_max = float("-inf")
    regul_sum = 0.0
    regul_count = 0
    for start, frames in _frame_batches(stack, args.batch_size, scale):
        reguls = _per_frame_reguls(frames, args.lambda_scale)
        regul_min = min(regul_min, float(reguls.min()))
        regul_max = max(regul_max, float(reguls.max()))
        regul_sum += float(reguls.sum())
        regul_count += len(reguls)
        per_frame = _run_cpp(
            frames,
            reguls,
            backend=args.backend,
            sigma=sigma,
            **grid.as_kwargs(stack.shape[2]),
            max_spikes=args.max_spikes,
            n_threads=args.n_threads,
        )
        for i, (a, x) in enumerate(per_frame, start=start):
            if a is None or len(a) == 0:
                continue
            a32 = a.astype(np.float32).reshape(-1)
            x32 = x.astype(np.float32).reshape(-1, 2)
            a_chunks.append(a32)
            x_chunks.append(x32)
            idx_chunks.append(np.full(len(a32), i, dtype=np.int32))
    elapsed = time.time() - t0
    print(
        f"    lambda range: [{regul_min:.2e}, {regul_max:.2e}]"
        f"  mean = {regul_sum / regul_count:.2e}"
    )
    print(f"[+] Reconstruction done in {elapsed:.1f} s")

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
