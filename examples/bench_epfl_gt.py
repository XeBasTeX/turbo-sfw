"""Score reconstruction accuracy against the EPFL MT0.N1.HD ground truth.

Downloads the challenge's ``activations.csv`` into a local cache (it is not
committed) and compares it with ``sfw.reconstruct_stack`` on frames kept apart
from any tuning. The stack is the simulated 2D sequence with an experimental
PSF, ``data_smlm/MT0.N1.HD-2D-Exp.tif``:

    uv run python examples/bench_epfl_gt.py
    uv run python examples/bench_epfl_gt.py --tune

With ``--tune``, lambda_scale and sigma are chosen on 100 frames by maximising
the Jaccard index at 100 nm, as Denoyelle et al. (2019, §5.3.2) do for their
microscopy experiments, then scored once on the 500 held-out frames.

Scores use greedy one-to-one matching within a radius. They are not comparable
with the challenge leaderboard, which uses its own assessment tool.
Dataset: https://srm.epfl.ch/srm/dataset/challenge-3D-simulation/MT0.N1.HD/index.html
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import tifffile

import sfw

GT_URL = (
    "https://srm.epfl.ch/srm/dataset/challenge-3D-simulation/MT0.N1.HD/sample/"
    "activations.csv"
)
PIXEL_NM = 100.0
RADII_NM = (100.0, 250.0)


def load_ground_truth(cache: Path, n_frames: int) -> list[np.ndarray]:
    """Per-frame ``(n, 2)`` arrays of ``[x_nm, y_nm]`` true positions."""
    path = cache / "activations.csv"
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        print(f"[+] Downloading {GT_URL}")
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(GT_URL, tmp)  # nosec B310  # constant https URL
        tmp.replace(path)
    with path.open() as fh:
        rows = [row for row in list(csv.reader(fh))[1:] if row]
    table = np.array([[float(c) for c in row[1:4]] for row in rows])
    frames: list[list[np.ndarray]] = [[] for _ in range(n_frames)]
    for frame, x_nm, y_nm in table:
        frames[int(frame) - 1].append(np.array([x_nm, y_nm]))  # file is 1-based
    return [np.array(f).reshape(-1, 2) for f in frames]


def check_alignment(stack: np.ndarray, truth: list[np.ndarray]) -> None:
    """Fail loudly if the ground truth does not describe this stack."""
    signal = (stack - np.median(stack, axis=(1, 2), keepdims=True)).sum(axis=(1, 2))
    corr = np.corrcoef([len(t) for t in truth], signal)[0, 1]
    if corr < 0.5:
        raise SystemExit(
            f"ERROR: ground truth does not match this stack (corr={corr:.2f})."
        )


def positions_nm(result: sfw.Reconstruction) -> np.ndarray:
    """Solver ``[row, col]`` pixels to ``[x_nm, y_nm]`` at pixel centres."""
    px = result.to_pixels()
    return np.column_stack((px[:, 1], px[:, 0])) * PIXEL_NM + 0.5 * PIXEL_NM


def score(results, truth: list[np.ndarray], radius: float) -> dict[str, float]:
    tp = fp = fn = 0
    errors: list[np.ndarray] = []
    for result, gt in zip(results, truth, strict=True):
        pred = positions_nm(result)
        if len(pred) and len(gt):
            d = np.linalg.norm(pred[:, None] - gt[None], axis=2)
            pairs = sorted((d[i, j], i, j) for i, j in zip(*np.nonzero(d <= radius)))
        else:
            pairs = []
        used_p: set[int] = set()
        used_g: set[int] = set()
        for _, i, j in pairs:
            if i not in used_p and j not in used_g:
                used_p.add(int(i))
                used_g.add(int(j))
                errors.append(pred[i] - gt[j])
        tp += len(used_p)
        fp += len(pred) - len(used_p)
        fn += len(gt) - len(used_g)
    rmse = float(np.sqrt(np.mean(np.sum(np.square(errors), axis=1)))) if errors else 0.0
    return {
        "jaccard": tp / max(tp + fp + fn, 1),
        "recall": tp / max(tp + fn, 1),
        "precision": tp / max(tp + fp, 1),
        "rmse_nm": rmse,
    }


def evaluate(stack, truth, idx, *, sigma_px, lambda_scale, args) -> dict:
    t0 = time.perf_counter()
    rec = sfw.reconstruct_stack(
        stack[idx],
        sfw.GaussianPSF(sigma_px),
        lambda_scale=lambda_scale,
        max_iter=args.max_iter,
        backend=args.backend,
        n_threads=args.n_threads,
    )
    wall = time.perf_counter() - t0
    gt = [truth[i] for i in idx]
    return {
        "sigma_px": sigma_px,
        "lambda_scale": lambda_scale,
        "frames": len(idx),
        "scores": {f"{r:g}nm": score(rec.results, gt, r) for r in RADII_NM},
        "spikes_per_frame": len(rec.a) / len(idx),
        "iters_per_frame": float(np.mean([len(r.energy) for r in rec.results])),
        "stop_reasons": dict(rec.stop_reasons),
        "wall_s": wall,
    }


def show(label: str, res: dict) -> None:
    print(f"\n{label}: sigma={res['sigma_px']:.3f}px lambda={res['lambda_scale']:g}")
    for radius, s in res["scores"].items():
        print(
            f"  r={radius:>7}: Jaccard={s['jaccard']:.3f} recall={s['recall']:.3f} "
            f"precision={s['precision']:.3f} rmse={s['rmse_nm']:.1f}nm"
        )
    print(
        f"  spikes/frame={res['spikes_per_frame']:.1f} "
        f"iterations/frame={res['iters_per_frame']:.1f} "
        f"stops={res['stop_reasons']} wall={res['wall_s']:.1f}s"
    )


def main() -> int:
    p = argparse.ArgumentParser(
        description="Score reconstruction accuracy against EPFL ground truth."
    )
    p.add_argument("--stack", type=Path, default=Path("data_smlm/MT0.N1.HD-2D-Exp.tif"))
    p.add_argument("--cache", type=Path, default=Path(".cache/epfl/MT0.N1.HD"))
    p.add_argument("--backend", choices=("cpp", "ceres"), default="cpp")
    p.add_argument("--max-iter", type=int, default=sfw.DEFAULT_MAX_ITER)
    p.add_argument("--n-threads", type=int, default=4)
    p.add_argument("--tune", action="store_true", help="Tune on 100 frames first.")
    p.add_argument("--json", type=Path, help="Also write the results as JSON.")
    args = p.parse_args()

    if not args.stack.exists():
        raise SystemExit(
            f"ERROR: stack not found: {args.stack}. Download "
            "MT0.N1.HD-2D-Exp-as-stack from the dataset page in this script's "
            "docstring, or pass its location with --stack."
        )
    stack = tifffile.imread(args.stack)
    if stack.shape != (2500, 64, 64):
        raise SystemExit(f"ERROR: unexpected stack shape {stack.shape}")
    truth = load_ground_truth(args.cache, len(stack))
    check_alignment(stack, truth)
    tune_idx = np.arange(0, 2500, 25)
    test_idx = np.arange(2, 2500, 5)

    sample = np.asarray(stack[:10], dtype=np.float64) / float(stack.max())
    sigma_px = sfw.estimate_psf_sigma(sample)
    if sigma_px is None:
        raise SystemExit("ERROR: could not estimate the PSF width.")
    lambda_scale = sfw.DEFAULT_LAMBDA_SCALE
    print(f"[+] {len(test_idx)} test frames, estimated sigma = {sigma_px:.3f}px")

    out: dict = {
        "default": evaluate(
            stack,
            truth,
            test_idx,
            sigma_px=sigma_px,
            lambda_scale=lambda_scale,
            args=args,
        )
    }
    show("Defaults (estimated sigma, default lambda)", out["default"])

    if args.tune:
        best = (-1.0, sigma_px, lambda_scale)
        for s in (1.3, 1.5, sigma_px, 1.8):
            for lam in (1.0, 2.0, 3.0, 5.0, 8.0):
                res = evaluate(
                    stack, truth, tune_idx, sigma_px=s, lambda_scale=lam, args=args
                )
                jac = res["scores"]["100nm"]["jaccard"]
                print(
                    f"  tune sigma={s:.3f} lambda={lam:<3g} J100={jac:.3f}", flush=True
                )
                if jac > best[0]:
                    best = (jac, s, lam)
        out["tuned"] = evaluate(
            stack, truth, test_idx, sigma_px=best[1], lambda_scale=best[2], args=args
        )
        show("Tuned on held-apart frames", out["tuned"])

    if args.json:
        args.json.write_text(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
