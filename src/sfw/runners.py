# -*- coding: utf-8 -*-
"""CPU and GPU frame-processing paths for SFW."""

import multiprocessing as mp
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from tqdm import tqdm

from sfw.background import estimate_background

if TYPE_CHECKING:
    from sfw import torch_sfw as cudavenant


@dataclass
class FrameResult:
    a: np.ndarray
    x: np.ndarray
    n_spikes: int
    lambda_used: float
    energy: float
    runtime: float
    max_eta: float  # final dual certificate value; < 1 means clean convergence


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------


def _ckpt_path(checkpoint_dir: Path, i: int) -> Path:
    return checkpoint_dir / f"frame_{i:04d}.npz"


def _save_checkpoint(path: Path, result: FrameResult) -> None:
    np.savez(
        path,
        a=result.a,
        x=result.x,
        n_spikes=result.n_spikes,
        lambda_used=result.lambda_used,
        energy=result.energy,
        runtime=result.runtime,
        max_eta=result.max_eta,
    )


def _load_checkpoint(path: Path) -> FrameResult:
    data = np.load(path)
    return FrameResult(
        a=data["a"],
        x=data["x"],
        n_spikes=int(data["n_spikes"]),
        lambda_used=float(data["lambda_used"]),
        energy=float(data["energy"]),
        runtime=float(data["runtime"]),
        max_eta=float(data["max_eta"]),
    )


def _split_cached(
    frames: list, checkpoint_dir: Path | None
) -> tuple[list, list[tuple[int, object]]]:
    """Load cached results; return (results_list, pending (index, frame) pairs)."""
    results: list[FrameResult | None] = [None] * len(frames)
    pending = []
    for i, frame_np in enumerate(frames):
        if checkpoint_dir is not None:
            ckpt = _ckpt_path(checkpoint_dir, i)
            if ckpt.exists():
                results[i] = _load_checkpoint(ckpt)
                continue
        pending.append((i, frame_np))
    return results, pending


# ---------------------------------------------------------------------------
# Shared frame processing logic
# ---------------------------------------------------------------------------


def _process_single_frame(
    frame_np: np.ndarray,
    domain: "cudavenant.Domain2D",
    lambda_scale: float,
    iteration: int,
) -> FrameResult:
    import torch

    from sfw import torch_sfw as cudavenant

    t0 = time.perf_counter()
    bg = estimate_background(frame_np)
    regul = lambda_scale * bg.noise_std
    acquisition = torch.from_numpy(frame_np).to(domain.dev) - bg.level
    m, nrj, max_eta = cudavenant.SFW(
        acquisition, domain, regul=regul, nIter=iteration, printInline=False
    )
    return FrameResult(
        a=m.a.cpu().numpy(),
        x=m.x.cpu().numpy(),
        n_spikes=m.N,
        lambda_used=regul,
        energy=float(nrj[-1]) if len(nrj) > 0 else 0.0,
        runtime=time.perf_counter() - t0,
        max_eta=max_eta,
    )


# ---------------------------------------------------------------------------
# CPU path (multiprocessing)
# ---------------------------------------------------------------------------


def _init_worker():
    import torch

    torch.set_num_threads(1)


def _process_frame_cpu(args):
    from sfw import torch_sfw as cudavenant

    i, frame_np, X_GAUCHE, X_DROIT, N_ECH, SIGMA, lambda_scale, iteration = args
    domain = cudavenant.Domain2D(X_GAUCHE, X_DROIT, N_ECH, SIGMA)
    return i, _process_single_frame(frame_np, domain, lambda_scale, iteration)


def run_cpu(
    frames,
    X_GAUCHE,
    X_DROIT,
    N_ECH,
    SIGMA,
    lambda_scale,
    iteration,
    checkpoint_dir=None,
) -> list[FrameResult]:
    checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir is not None else None
    results, pending = _split_cached(frames, checkpoint_dir)
    tasks = [
        (i, frame_np, X_GAUCHE, X_DROIT, N_ECH, SIGMA, lambda_scale, iteration)
        for i, frame_np in pending
    ]

    if tasks:
        n_workers = min(len(tasks), os.cpu_count() or 1)
        with mp.Pool(processes=n_workers, initializer=_init_worker) as pool:
            with tqdm(total=len(tasks), desc="Frames (CPU)", unit="fr") as pbar:
                for i, result in pool.imap_unordered(_process_frame_cpu, tasks):
                    results[i] = result
                    if checkpoint_dir is not None:
                        _save_checkpoint(_ckpt_path(checkpoint_dir, i), result)
                    pbar.update()

    return results


# ---------------------------------------------------------------------------
# JAX path (static, compiled once)
# ---------------------------------------------------------------------------


def run_jax(
    frames,
    X_GAUCHE,
    X_DROIT,
    Ny,
    Nx,
    SIGMA,
    lambda_scale,
    iteration,
    checkpoint_dir=None,
    device: str | None = None,
) -> list[FrameResult]:
    """Process frames with the JAX static SFW (compiled once, reused per frame).

    ``iteration`` sets ``max_spikes`` — the maximum number of Diracs the static
    buffer can hold.  Compilation happens on the first call; all subsequent
    frames reuse the cached XLA kernel.

    ``device`` optionally overrides the JAX backend used for this run
    (``"gpu"``, ``"cpu"``, or ``None`` to use ``jax.default_backend()``).
    When a GPU backend is selected, NUFFT phi is used automatically (CC-agnostic).
    """
    import jax
    import jax.numpy as jnp

    from sfw.jax_sfw import make_sfw_static

    if device is not None:
        jax.config.update("jax_default_device", jax.devices(device)[0])

    backend = jax.default_backend()
    checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir is not None else None
    results, pending = _split_cached(frames, checkpoint_dir)

    if not pending:
        return results

    print(
        f"[JAX] Compiling static SFW (max_spikes={iteration}, backend={backend})...",
        flush=True,
    )
    sfw_run = make_sfw_static(Ny, Nx, X_GAUCHE, X_DROIT, SIGMA, max_spikes=iteration)
    sfw_run(jnp.zeros((Ny, Nx), dtype=jnp.float32), 1e-3)  # warm-up / compile
    print(f"[JAX] Ready — processing {len(pending)} frames", flush=True)

    for i, frame_np in tqdm(pending, desc="Frames (JAX)", unit="fr"):
        t0 = time.perf_counter()
        bg = estimate_background(frame_np)
        regul = lambda_scale * bg.noise_std
        acquis = jnp.array(frame_np - bg.level, dtype=jnp.float32)
        r = sfw_run(acquis, float(regul))
        fr = FrameResult(
            a=r.a,
            x=r.x,
            n_spikes=r.n_spikes,
            lambda_used=regul,
            energy=float(r.nrj[-1]) if len(r.nrj) > 0 else 0.0,
            runtime=time.perf_counter() - t0,
            max_eta=r.max_eta,
        )
        results[i] = fr
        if checkpoint_dir is not None:
            _save_checkpoint(_ckpt_path(checkpoint_dir, i), fr)

    return results


# ---------------------------------------------------------------------------
# JAX parallel path (CPU shard_map across virtual devices)
# ---------------------------------------------------------------------------


def run_jax_parallel(
    frames,
    X_GAUCHE,
    X_DROIT,
    Ny,
    Nx,
    SIGMA,
    lambda_scale,
    iteration,
    checkpoint_dir=None,
) -> list[FrameResult]:
    """Process frames with JAX shard_map across all virtual CPU devices.

    Requires ``XLA_FLAGS=--xla_force_host_platform_device_count=N`` to be set
    **before** JAX is imported (e.g. at the top of the calling script).
    Each virtual device runs the full static SFW independently; no inter-device
    communication occurs.

    Frames are processed in batches of ``n_devices``.  The last batch is padded
    with dummy frames if ``len(pending) % n_devices != 0``; their results are
    discarded.  Each frame uses its own background-estimated regularisation.
    """
    import jax.numpy as jnp

    from sfw.jax_sfw import make_sfw_parallel

    checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir is not None else None
    results, pending = _split_cached(frames, checkpoint_dir)

    if not pending:
        return results

    run_batch, n_dev = make_sfw_parallel(
        Ny, Nx, X_GAUCHE, X_DROIT, SIGMA, max_spikes=iteration, backend="cpu"
    )
    print(
        f"[JAX parallel] {n_dev} CPU device(s), {len(pending)} frames to process",
        flush=True,
    )

    # Warm-up / compile
    print("[JAX parallel] Compiling (first batch)...", flush=True)
    dummy_frames = jnp.zeros((n_dev, Ny, Nx), dtype=jnp.float32)
    dummy_reguls = jnp.ones(n_dev, dtype=jnp.float32) * 1e-3
    run_batch(dummy_frames, dummy_reguls)
    print("[JAX parallel] Ready", flush=True)

    n_batches = (len(pending) + n_dev - 1) // n_dev
    for batch_idx in tqdm(
        range(n_batches), desc="Batches (JAX parallel)", unit="batch"
    ):
        batch = pending[batch_idx * n_dev : (batch_idx + 1) * n_dev]
        pad = n_dev - len(batch)

        batch_frames_np = []
        batch_reguls_list = []
        batch_indices = []
        for idx, frame_np in batch:
            frame_np = np.asarray(frame_np)
            bg = estimate_background(frame_np)
            regul = lambda_scale * bg.noise_std
            batch_frames_np.append((frame_np - bg.level).astype(np.float32))
            batch_reguls_list.append(float(regul))
            batch_indices.append(idx)

        # Pad last batch with dummy data so shard_map always gets n_dev frames
        for _ in range(pad):
            batch_frames_np.append(np.zeros((Ny, Nx), dtype=np.float32))
            batch_reguls_list.append(1e-3)

        t0 = time.perf_counter()
        frames_arr = jnp.asarray(np.stack(batch_frames_np, axis=0))
        reguls_arr = jnp.asarray(batch_reguls_list, dtype=jnp.float32)
        sfw_results = run_batch(frames_arr, reguls_arr)
        runtime = time.perf_counter() - t0

        for k, idx in enumerate(batch_indices):
            r = sfw_results[k]
            fr = FrameResult(
                a=r.a,
                x=r.x,
                n_spikes=r.n_spikes,
                lambda_used=batch_reguls_list[k],
                energy=float(r.nrj[-1]) if len(r.nrj) > 0 else 0.0,
                runtime=runtime / n_dev,
                max_eta=r.max_eta,
            )
            results[idx] = fr
            if checkpoint_dir is not None:
                _save_checkpoint(_ckpt_path(checkpoint_dir, idx), fr)

    return results


# ---------------------------------------------------------------------------
# GPU path (sequential)
# ---------------------------------------------------------------------------


def run_gpu(
    frames,
    X_GAUCHE,
    X_DROIT,
    N_ECH,
    SIGMA,
    lambda_scale,
    iteration,
    checkpoint_dir=None,
) -> list[FrameResult]:
    from sfw import torch_sfw as cudavenant

    dev = "cuda"
    checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir is not None else None
    results, pending = _split_cached(frames, checkpoint_dir)

    domain = cudavenant.Domain2D(X_GAUCHE, X_DROIT, N_ECH, SIGMA, dev=dev)
    for i, frame_np in tqdm(pending, desc="Frames (GPU)", unit="fr"):
        result = _process_single_frame(frame_np, domain, lambda_scale, iteration)
        results[i] = result
        if checkpoint_dir is not None:
            _save_checkpoint(_ckpt_path(checkpoint_dir, i), result)

    return results
