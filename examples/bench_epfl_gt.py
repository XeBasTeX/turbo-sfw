"""Score reconstruction accuracy against the EPFL MT0.N1.HD ground truth.

Downloads the challenge's ``activations.csv`` into a local cache (it is not
committed) and compares it with ``sfw.reconstruct_stack`` on frames kept apart
from any tuning. The stack is the simulated 2D sequence with an experimental
PSF, ``data_smlm/MT0.N1.HD-2D-Exp.tif``:

    uv run python examples/bench_epfl_gt.py
    uv run python examples/bench_epfl_gt.py --tune

With ``--tune``, lambda_scale and sigma are chosen on 100 frames by maximising
the Jaccard index at 100 nm, as Denoyelle et al. (2019, §5.3.2) do for their
microscopy experiments, then scored once on the 500 held-out frames. The best
candidate replaces the defaults only if it beats them beyond sampling noise:
the lower end of the 95 % bootstrap interval of its Jaccard gain must be above
zero. Many settings score within noise of each other here, and a winner picked
on 100 frames alone was often worse on the held-out ones.

Each Jaccard index comes with a 95 % interval from resampling frames. The
tuning frames sit 2 and 3 frames from test frames, and a molecule often stays
on that long: about 9 % of test emitters also appear in a tuning frame. With
only two parameters tuned, that overlap leaks little.

Scores use greedy one-to-one matching within a radius, over every true
emitter. A second, "challenge-style" score follows the assessment of the 2016
challenge (Sage et al. 2019, Methods): emitters and detections within 450 nm of
the border are left out, only the 75 % brightest activations count (a detection
paired to a dimmer one counts neither way), and the radius is 250 nm. Neither is
the challenge's own tool, so neither can be compared exactly with its
leaderboard.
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
FOV_NM = 64 * PIXEL_NM
BORDER_NM = 450.0  # challenge assessment: the largest PSF radius
REPO = Path(__file__).resolve().parents[1]


def load_ground_truth(cache: Path, n_frames: int) -> list[np.ndarray]:
    """Per-frame ``(n, 3)`` arrays of ``[x_nm, y_nm, intensity]``."""
    path = cache / "activations.csv"
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        print(f"[+] Downloading {GT_URL}")
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(GT_URL, tmp)  # nosec B310  # constant https URL
        tmp.replace(path)
    with path.open() as fh:
        rows = [row for row in list(csv.reader(fh))[1:] if row]
    # Columns: index, frame (1-based), x, y, z (nm), intensity.
    table = np.array([[float(row[k]) for k in (1, 2, 3, 5)] for row in rows])
    frames: list[list[np.ndarray]] = [[] for _ in range(n_frames)]
    for frame, x_nm, y_nm, intensity in table:
        frames[int(frame) - 1].append(np.array([x_nm, y_nm, intensity]))
    return [np.array(f).reshape(-1, 3) for f in frames]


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


def _inside(xy: np.ndarray) -> np.ndarray:
    return np.all((xy > BORDER_NM) & (xy < FOV_NM - BORDER_NM), axis=1)


def score(
    results,
    truth: list[np.ndarray],
    radius: float,
    *,
    min_intensity: float | None = None,
) -> dict[str, float | list[float]]:
    """Greedy one-to-one matching within ``radius``, with a 95 % interval.

    With ``min_intensity`` (challenge style), emitters and detections within
    ``BORDER_NM`` of the border are left out, and true emitters dimmer than
    ``min_intensity`` are matched but not counted: neither they nor the
    detections paired to them enter the scores.
    """
    counts, errors = match_counts(results, truth, radius, min_intensity=min_intensity)
    tp, fp, fn = counts.sum(axis=0)
    rmse = float(np.sqrt(np.mean(np.sum(np.square(errors), axis=1)))) if errors else 0.0
    lo, hi = jaccard_interval(counts)
    return {
        "jaccard": float(_jaccard(counts)),
        "jaccard_ci": [lo, hi],
        "recall": tp / max(tp + fn, 1),
        "precision": tp / max(tp + fp, 1),
        "rmse_nm": rmse,
    }


def match_counts(
    results,
    truth: list[np.ndarray],
    radius: float,
    *,
    min_intensity: float | None = None,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Per-frame ``(tp, fp, fn)`` rows and the matched position errors."""
    counts = np.zeros((len(truth), 3), dtype=np.int64)
    errors: list[np.ndarray] = []
    for k, (result, gt_all) in enumerate(zip(results, truth, strict=True)):
        pred = positions_nm(result)
        gt = gt_all[:, :2]
        counted = np.ones(len(gt), dtype=bool)
        if min_intensity is not None:
            if len(pred):
                pred = pred[_inside(pred)]
            keep = _inside(gt)
            gt = gt[keep]
            counted = gt_all[keep, 2] >= min_intensity
        if len(pred) and len(gt):
            d = np.linalg.norm(pred[:, None] - gt[None], axis=2)
            pairs = sorted((d[i, j], i, j) for i, j in zip(*np.nonzero(d <= radius)))
        else:
            pairs = []
        used_p: set[int] = set()
        used_g: set[int] = set()
        dim_pairs = 0
        for _, i, j in pairs:
            if i not in used_p and j not in used_g:
                used_p.add(int(i))
                used_g.add(int(j))
                if counted[j]:
                    errors.append(pred[i] - gt[j])
                else:
                    dim_pairs += 1
        tp = len(used_p) - dim_pairs
        counts[k] = (tp, len(pred) - len(used_p), int(counted.sum()) - tp)
    return counts, errors


def _jaccard(counts: np.ndarray) -> np.ndarray:
    """Jaccard index of summed counts; batched over leading axes."""
    tp, fp, fn = counts.sum(axis=-2).T
    return tp / np.maximum(tp + fp + fn, 1)


def jaccard_interval(
    counts: np.ndarray, baseline: np.ndarray | None = None, n_boot: int = 2000
) -> tuple[float, float]:
    """95 % bootstrap interval of the Jaccard index, resampling frames.

    With ``baseline`` (per-frame counts of another method on the same frames),
    the interval is of the paired difference ``J(counts) - J(baseline)``.
    """
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(counts), size=(n_boot, len(counts)))
    stat = _jaccard(counts[idx])
    if baseline is not None:
        stat = stat - _jaccard(baseline[idx])
    lo, hi = np.percentile(stat, [2.5, 97.5])
    return float(lo), float(hi)


def evaluate(
    stack, truth, idx, *, sigma_px, lambda_scale, args
) -> tuple[dict, np.ndarray]:
    """Scores on frames ``idx``, and the per-frame counts at 100 nm."""
    t0 = time.perf_counter()
    rec = sfw.reconstruct_stack(
        stack[idx],
        sfw.GaussianPSF(sigma_px),
        lambda_scale=lambda_scale,
        max_iter=args.max_iter,
        backend=args.backend,
        options=sfw.SolverOptions(adaptive_seed=not args.no_adaptive_seed),
        n_threads=args.n_threads,
    )
    wall = time.perf_counter() - t0
    gt = [truth[i] for i in idx]
    # The challenge keeps the 75 % brightest activations of the whole dataset.
    min_intensity = float(np.quantile(np.concatenate([t[:, 2] for t in truth]), 0.25))
    scores = {f"{r:g}nm": score(rec.results, gt, r) for r in RADII_NM}
    scores["challenge"] = score(rec.results, gt, 250.0, min_intensity=min_intensity)
    counts100, _ = match_counts(rec.results, gt, 100.0)
    return {
        "sigma_px": sigma_px,
        "lambda_scale": lambda_scale,
        "frames": len(idx),
        "scores": scores,
        "spikes_per_frame": len(rec.a) / len(idx),
        "iters_per_frame": float(np.mean([len(r.energy) for r in rec.results])),
        "stop_reasons": dict(rec.stop_reasons),
        "wall_s": wall,
    }, counts100


def show(label: str, res: dict) -> None:
    print(f"\n{label}: sigma={res['sigma_px']:.3f}px lambda={res['lambda_scale']:g}")
    for key, s in res["scores"].items():
        name = "challenge" if key == "challenge" else f"r={key:>7}"
        print(
            f"  {name:>9}: Jaccard={s['jaccard']:.3f} "
            f"[{s['jaccard_ci'][0]:.3f}, {s['jaccard_ci'][1]:.3f}] recall={s['recall']:.3f} "
            f"precision={s['precision']:.3f} rmse={s['rmse_nm']:.1f}nm"
        )
    print(
        f"  spikes/frame={res['spikes_per_frame']:.1f} "
        f"iterations/frame={res['iters_per_frame']:.1f} "
        f"stops={res['stop_reasons']} wall={res['wall_s']:.1f}s"
    )


def tune(stack, truth, tune_idx, test_idx, sigma_px: float, args) -> dict:
    """Grid-search sigma and lambda_scale; keep the defaults unless clearly beaten."""
    default = (sigma_px, sfw.DEFAULT_LAMBDA_SCALE)
    counts: dict[tuple[float, float], np.ndarray] = {}
    for s in (1.3, 1.5, sigma_px, 1.8):
        for lam in (1.0, 2.0, 3.0, 5.0, 8.0):
            res, counts[s, lam] = evaluate(
                stack, truth, tune_idx, sigma_px=s, lambda_scale=lam, args=args
            )
            jac = res["scores"]["100nm"]["jaccard"]
            print(f"  tune sigma={s:.3f} lambda={lam:<3g} J100={jac:.3f}", flush=True)
    best = max(counts, key=lambda k: _jaccard(counts[k]))
    if best != default:
        lo, hi = jaccard_interval(counts[best], baseline=counts[default])
        gain = _jaccard(counts[best]) - _jaccard(counts[default])
        verdict = (
            "clearly better, using it"
            if lo > 0
            else "within noise, keeping the defaults"
        )
        print(
            f"  best sigma={best[0]:.3f} lambda={best[1]:g}: J100 gain {gain:+.3f} "
            f"[{lo:+.3f}, {hi:+.3f}], {verdict}"
        )
        if lo <= 0:
            best = default
    res, _ = evaluate(
        stack, truth, test_idx, sigma_px=best[0], lambda_scale=best[1], args=args
    )
    return res


def main() -> int:
    p = argparse.ArgumentParser(
        description="Score reconstruction accuracy against EPFL ground truth."
    )
    p.add_argument(
        "--stack", type=Path, default=REPO / "data_smlm/MT0.N1.HD-2D-Exp.tif"
    )
    p.add_argument("--cache", type=Path, default=REPO / ".cache/epfl/MT0.N1.HD")
    p.add_argument("--backend", choices=("cpp", "ceres"), default="cpp")
    p.add_argument("--max-iter", type=int, default=sfw.DEFAULT_MAX_ITER)
    p.add_argument("--n-threads", type=int, default=4)
    p.add_argument(
        "--no-adaptive-seed",
        action="store_true",
        help="Stop on the first repeated peak.",
    )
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

    out: dict = {}
    out["default"], _ = evaluate(
        stack, truth, test_idx, sigma_px=sigma_px, lambda_scale=lambda_scale, args=args
    )
    show("Defaults (estimated sigma, default lambda)", out["default"])

    if args.tune:
        out["tuned"] = tune(stack, truth, tune_idx, test_idx, sigma_px, args)
        show("Tuned on held-apart frames", out["tuned"])

    if args.json:
        args.json.write_text(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
