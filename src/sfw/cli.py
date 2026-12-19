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
import math
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import cast

import numpy as np

from sfw.grid import Grid
from sfw.pipeline import DEFAULT_LAMBDA_SCALE, StackReconstruction, reconstruct_stack
from sfw.psf import GaussianPSF, PSFLike, estimate_psf_sigma
from sfw.regularization import LAMBDA_METHODS, LambdaMethod
from sfw.solver import DEFAULT_MAX_ITER


def _int_at_least(minimum: int) -> Callable[[str], int]:
    """argparse ``type=``: an int >= ``minimum``."""

    def parse(raw: str) -> int:
        try:
            value = int(raw)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"expected an int, got {raw!r}") from exc
        if value < minimum:
            bound = "> 0" if minimum == 1 else f">= {minimum}"
            raise argparse.ArgumentTypeError(f"must be {bound}, got {value}")
        return value

    return parse


_positive_int = _int_at_least(1)
_non_negative_int = _int_at_least(0)


def _lambda_arg(raw: str) -> float | LambdaMethod:
    """argparse ``type=``: a finite λ > 0, or an automatic method name."""
    lowered = raw.strip().lower()
    if lowered in LAMBDA_METHODS:
        return cast("LambdaMethod", lowered)
    try:
        value = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"expected a float or one of {LAMBDA_METHODS}, got {raw!r}"
        ) from exc
    if not (math.isfinite(value) and value > 0.0):
        raise argparse.ArgumentTypeError(f"must be > 0, got {raw}")
    return value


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
    lam_group = p.add_mutually_exclusive_group()
    lam_group.add_argument(
        "--lambda-scale",
        type=_lambda_arg,
        default=None,
        help="Regularisation = lambda_scale * per-frame noise_std, scaled by "
        "the PSF width relative to 1.5 px "
        f"(default {DEFAULT_LAMBDA_SCALE:g}), or 'auto' / 'certificate' / "
        "'ebic' / 'cv' to calibrate from a sample of frames.",
    )
    lam_group.add_argument(
        "--regul",
        type=_lambda_arg,
        default=None,
        help="Fixed regularisation λ for every frame (in input units), or "
        "'auto' / 'certificate' / 'ebic' / 'cv' for per-frame estimation.",
    )
    p.add_argument(
        "--max-iter",
        type=_positive_int,
        default=DEFAULT_MAX_ITER,
        help="Cap on SFW iterations, and so on detections, per frame "
        f"(default {DEFAULT_MAX_ITER}).",
    )
    p.add_argument(
        "--backend",
        choices=("cpp", "ceres"),
        default="cpp",
        help="Solver backend (default cpp).",
    )
    p.add_argument(
        "--n-frames",
        type=_positive_int,
        default=None,
        help="Limit reconstruction to the first N frames (default: all).",
    )
    p.add_argument(
        "--n-threads",
        type=_non_negative_int,
        default=0,
        help="Threads for the cpp/ceres batch runner (0 = hardware concurrency).",
    )
    p.add_argument(
        "--batch-size",
        type=_positive_int,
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
    """Build the Grid from --origin/--pitch."""
    Nx = stack.shape[2]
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


def _lambda_choice(
    args: argparse.Namespace,
) -> tuple[float | LambdaMethod | None, float | LambdaMethod | None]:
    """``(regul, lambda_scale)`` for :func:`reconstruct_stack`; one is None."""
    if args.regul is not None:
        return args.regul, None
    scale = DEFAULT_LAMBDA_SCALE if args.lambda_scale is None else args.lambda_scale
    return None, scale


def _report(rec: StackReconstruction, elapsed: float) -> None:
    print(
        f"    lambda range: [{rec.reguls.min():.2e}, {rec.reguls.max():.2e}]"
        f"  mean = {rec.reguls.mean():.2e}"
    )
    print(f"[+] Reconstruction done in {elapsed:.1f} s")
    print(f"    frames by stop reason: {dict(rec.stop_reasons)}")
    capped = rec.stop_reasons["max_iter"]
    if capped:
        print(
            f"[!] {capped}/{rec.n_frames} frames reached --max-iter, so that limit "
            "rather than --lambda-scale decided their detections. Consider raising "
            "either one.",
            file=sys.stderr,
        )


def _save(path: Path, rec: StackReconstruction) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        a=rec.a.astype(np.float32),
        x=rec.positions.astype(np.float32),
        pixels=rec.to_pixels().astype(np.float32),
        frame_idx=rec.frame_idx,
    )
    print(f"[+] Wrote {path}  ({len(rec.a)} total spikes)")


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
        raise SystemExit("ERROR: input contains no frames.")
    max_iter = args.max_iter
    # Computed once here: the PSF estimate needs it, and it spares the
    # pipeline a second pass over a memory-mapped stack.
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
    regul, lambda_scale = _lambda_choice(args)
    t0 = time.time()
    rec = reconstruct_stack(
        stack,
        psf,
        grid=grid,
        max_iter=max_iter,
        backend=args.backend,
        n_threads=args.n_threads,
        batch_size=args.batch_size,
        scale=scale,
        regul=regul,
        lambda_scale=lambda_scale,
    )
    _report(rec, time.time() - t0)
    _save(args.output, rec)
    return 0


if __name__ == "__main__":
    sys.exit(main())
