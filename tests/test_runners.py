"""Smoke tests for the multi-frame orchestration in sfw.runners.

We do not exercise the GPU path (`run_gpu`) — it requires a CUDA device and
is exercised by integration tests in WSL. The CPU multiprocessing path
(`run_cpu`) is exercised with a single frame to keep the pool spin-up cost low.

Tests cover:
  - run_jax processes a small synthetic stack end-to-end
  - run_cpu processes a single synthetic frame via mp.Pool
  - run_jax_parallel sharded across virtual CPU devices
  - checkpoint save/load round-trip preserves all FrameResult fields
  - _split_cached recognises existing checkpoints and skips them
"""

from __future__ import annotations

import os

# Heavy multiprocessing fork on macOS can deadlock with libdispatch when
# imported after Cocoa libs; disable the fork-safety guard so mp.Pool can
# spawn workers from within pytest.
os.environ.setdefault("OBJC_DISABLE_INITIALIZE_FORK_SAFETY", "YES")

import numpy as np
import pytest
import torch

from sfw.runners import (
    FrameResult,
    _ckpt_path,
    _load_checkpoint,
    _save_checkpoint,
    _split_cached,
    run_cpu,
    run_jax,
    run_jax_parallel,
)

from _helpers import DROIT, GAUCHE, N_ECH, SIGMA, make_synth_frame


# ── shared fixtures ──────────────────────────────────────────────────────────

LAMBDA_SCALE = 0.5  # multiplied by per-frame noise_std
ITER = 6


def _render_frame(positions, amplitudes, noise=0.0, seed=0):
    """Synthetic noisy frame with a non-zero pedestal so estimate_background
    does not divide by zero."""
    frame = make_synth_frame(positions, amplitudes, noise=noise, seed=seed)
    return frame + np.float32(0.01)


@pytest.fixture(scope="module")
def frames():
    """4 synthetic frames, each with 1 spike at varying positions."""
    return [
        _render_frame([[0.3, 0.5]], [1.0], noise=0.005, seed=0),
        _render_frame([[0.6, 0.4]], [1.0], noise=0.005, seed=1),
        _render_frame([[0.45, 0.7]], [1.0], noise=0.005, seed=2),
        _render_frame([[0.7, 0.3]], [1.0], noise=0.005, seed=3),
    ]


# ── checkpoint helpers ───────────────────────────────────────────────────────


class TestCheckpoint:
    def test_round_trip(self, tmp_path):
        fr = FrameResult(
            a=np.array([0.7, 0.3], dtype=np.float32),
            x=np.array([[0.2, 0.4], [0.6, 0.8]], dtype=np.float32),
            n_spikes=2,
            lambda_used=1.5e-3,
            energy=4.2e-4,
            runtime=0.123,
            max_eta=0.42,
        )
        path = _ckpt_path(tmp_path, 7)
        _save_checkpoint(path, fr)
        assert path.exists()

        loaded = _load_checkpoint(path)
        np.testing.assert_array_equal(loaded.a, fr.a)
        np.testing.assert_array_equal(loaded.x, fr.x)
        assert loaded.n_spikes == fr.n_spikes
        assert loaded.lambda_used == pytest.approx(fr.lambda_used)
        assert loaded.energy == pytest.approx(fr.energy)
        assert loaded.runtime == pytest.approx(fr.runtime)
        assert loaded.max_eta == pytest.approx(fr.max_eta)

    def test_split_cached_skips_existing(self, tmp_path, frames):
        # Pre-write a checkpoint for frame index 1.
        cached = FrameResult(
            a=np.array([1.0], dtype=np.float32),
            x=np.array([[0.5, 0.5]], dtype=np.float32),
            n_spikes=1,
            lambda_used=1e-3,
            energy=0.0,
            runtime=0.0,
            max_eta=0.5,
        )
        _save_checkpoint(_ckpt_path(tmp_path, 1), cached)

        results, pending = _split_cached(frames, tmp_path)
        assert results[1] is not None
        assert results[1].n_spikes == 1
        # Indices in `pending` are the frames *without* checkpoints.
        pending_ids = [i for i, _ in pending]
        assert 1 not in pending_ids
        assert set(pending_ids) == {0, 2, 3}

    def test_split_cached_no_checkpoint_dir(self, frames):
        """When checkpoint_dir is None, all frames are pending."""
        results, pending = _split_cached(frames, None)
        assert all(r is None for r in results)
        assert [i for i, _ in pending] == list(range(len(frames)))


# ── run_jax (sequential JAX static) ──────────────────────────────────────────


class TestRunJax:
    def test_processes_all_frames(self, frames):
        results = run_jax(
            frames, GAUCHE, DROIT, N_ECH, N_ECH, SIGMA, LAMBDA_SCALE, ITER
        )
        assert len(results) == len(frames)
        assert all(r is not None for r in results)
        # Every result should contain at least the one ground-truth spike.
        for r in results:
            assert r.n_spikes >= 1, f"frame produced {r.n_spikes} spikes"
            assert r.runtime > 0.0
            assert isinstance(r.a, np.ndarray)
            assert isinstance(r.x, np.ndarray)

    def test_checkpoint_resume(self, frames, tmp_path):
        """First call writes checkpoints; second call should reuse them."""
        # First run — populate checkpoints.
        run_jax(
            frames[:2],
            GAUCHE,
            DROIT,
            N_ECH,
            N_ECH,
            SIGMA,
            LAMBDA_SCALE,
            ITER,
            checkpoint_dir=tmp_path,
        )
        assert _ckpt_path(tmp_path, 0).exists()
        assert _ckpt_path(tmp_path, 1).exists()

        # Second run — touch the cached files' mtime to verify they aren't re-written.
        mtimes_before = {i: _ckpt_path(tmp_path, i).stat().st_mtime for i in range(2)}
        results = run_jax(
            frames[:2],
            GAUCHE,
            DROIT,
            N_ECH,
            N_ECH,
            SIGMA,
            LAMBDA_SCALE,
            ITER,
            checkpoint_dir=tmp_path,
        )
        mtimes_after = {i: _ckpt_path(tmp_path, i).stat().st_mtime for i in range(2)}
        assert mtimes_before == mtimes_after, "Cached checkpoints were rewritten"
        assert all(r is not None for r in results)


# ── run_jax_parallel ─────────────────────────────────────────────────────────


class TestRunJaxParallel:
    def test_matches_sequential(self, frames):
        """Parallel and sequential should produce the same spike counts.

        Positions may drift slightly because the static and shard_map kernels
        compile separately, but spike counts and amplitudes should agree.
        """
        seq = run_jax(frames, GAUCHE, DROIT, N_ECH, N_ECH, SIGMA, LAMBDA_SCALE, ITER)
        par = run_jax_parallel(
            frames, GAUCHE, DROIT, N_ECH, N_ECH, SIGMA, LAMBDA_SCALE, ITER
        )
        assert len(par) == len(seq)
        for s, p in zip(seq, par):
            assert s.n_spikes == p.n_spikes


# ── run_cpu (multiprocessing path) ───────────────────────────────────────────


class TestRunCpu:
    def test_single_frame(self, frames):
        """One frame keeps the pool spin-up cheap; we only verify the path runs."""
        torch.set_num_threads(1)  # safety: child workers also set this
        results = run_cpu(frames[:1], GAUCHE, DROIT, N_ECH, SIGMA, LAMBDA_SCALE, ITER)
        assert len(results) == 1
        r = results[0]
        assert r is not None
        assert r.n_spikes >= 1
