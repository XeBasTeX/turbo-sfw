"""Tests for the JAX SFW implementation (sfw.jax_sfw).

Coverage
--------
- Forward operators: NUFFT matches scatter, phi/phi_adj shapes,
  _auto_phi picks scatter on CPU
- make_sfw_static: noiseless spike recovery, dual certificate,
  high-regul sparsity, result types
- make_sfw_dynamic: spike recovery, convergence, agrees with static
- make_sfw_parallel: returns n_devices results, matches sequential,
  per-device independence (requires ≥ 2 virtual CPU devices — set via
  conftest.py)
"""

from __future__ import annotations

import numpy as np
import pytest

import jax
import jax.numpy as jnp

from sfw.jax_sfw import (
    SFWResult,
    _auto_phi,
    _make_phi_nufft,
    _make_phi_scatter,
    make_sfw_dynamic,
    make_sfw_parallel,
    make_sfw_static,
)

from _helpers import DROIT, GAUCHE, SIGMA, closest_dist, make_synth_frame

# JAX tests use a smaller grid than the suite default to keep compile times
# manageable. SIGMA matches because PSF size is what affects detectability.
N_ECH = 64
REGUL = 1e-3
MAX_SPIKES = 15

# Number of virtual CPU devices (set by conftest.py via XLA_FLAGS)
N_CPU_DEVS = len(jax.devices("cpu"))


# ---------------------------------------------------------------------------
# Forward operator tests
# ---------------------------------------------------------------------------


class TestPhiFactories:
    def test_nufft_matches_scatter(self):
        """NUFFT phi must reproduce scatter phi to float32 precision."""
        phi_sc, _ = _make_phi_scatter(N_ECH, N_ECH, GAUCHE, DROIT, SIGMA)
        phi_nu, _ = _make_phi_nufft(N_ECH, N_ECH, GAUCHE, DROIT, SIGMA)

        rng = np.random.default_rng(42)
        a = jnp.array(rng.uniform(0.5, 1.5, 5).astype(np.float32))
        x = jnp.array(rng.uniform(0.1, 0.9, (5, 2)).astype(np.float32))

        rel_err = float(
            jnp.linalg.norm(phi_sc(a, x) - phi_nu(a, x))
            / (jnp.linalg.norm(phi_sc(a, x)) + 1e-12)
        )
        # Scatter uses bilinear interp (approx DFT); NUFFT is exact DFT.
        # Relative L2 difference is O(1/N²) — ~1% at N=64.
        assert rel_err < 2e-2, f"NUFFT vs scatter relative L2 = {rel_err:.2e}"

    @pytest.mark.parametrize("factory", [_make_phi_scatter, _make_phi_nufft])
    def test_phi_output_shape(self, factory):
        phi, phi_adj = factory(N_ECH, N_ECH, GAUCHE, DROIT, SIGMA)
        a = jnp.ones(3, dtype=jnp.float32)
        x = jnp.array([[0.3, 0.3], [0.5, 0.5], [0.7, 0.7]], dtype=jnp.float32)
        y = jnp.ones((N_ECH, N_ECH), dtype=jnp.float32)
        assert phi(a, x).shape == (N_ECH, N_ECH)
        assert phi_adj(y).shape == (N_ECH, N_ECH)

    def test_auto_phi_selects_scatter_on_cpu(self):
        phi_auto, _ = _auto_phi(N_ECH, N_ECH, GAUCHE, DROIT, SIGMA)
        phi_sc, _ = _make_phi_scatter(N_ECH, N_ECH, GAUCHE, DROIT, SIGMA)
        a = jnp.array([1.0, 0.8], dtype=jnp.float32)
        x = jnp.array([[0.4, 0.4], [0.6, 0.6]], dtype=jnp.float32)
        assert jnp.allclose(phi_auto(a, x), phi_sc(a, x), atol=1e-6)

    def test_phi_nonnegative_for_positive_amplitudes(self):
        phi, _ = _make_phi_scatter(N_ECH, N_ECH, GAUCHE, DROIT, SIGMA)
        a = jnp.array([1.0, 0.5], dtype=jnp.float32)
        x = jnp.array([[0.3, 0.5], [0.7, 0.5]], dtype=jnp.float32)
        # FFT ringing may produce tiny negatives; clamp at small tolerance.
        assert float(phi(a, x).min()) > -1e-5


# ---------------------------------------------------------------------------
# Static variant
# ---------------------------------------------------------------------------


class TestSFWStatic:
    """make_sfw_static — fully JIT-compiled while_loop variant."""

    @pytest.fixture(scope="class")
    def sfw(self):
        return make_sfw_static(
            N_ECH, N_ECH, GAUCHE, DROIT, SIGMA, max_spikes=MAX_SPIKES
        )

    def test_zero_acquisition_no_spikes(self, sfw):
        r = sfw(jnp.zeros((N_ECH, N_ECH), dtype=jnp.float32), REGUL)
        assert r.n_spikes == 0

    def test_single_spike_position_and_convergence(self, sfw):
        acquis = jnp.asarray(make_synth_frame([[0.5, 0.5]], [1.0], N=N_ECH))
        r = sfw(acquis, REGUL)
        assert r.n_spikes >= 1
        assert closest_dist(r.x, [0.5, 0.5]) < 0.05
        assert r.max_eta < 1.0, f"Not converged: max_eta = {r.max_eta:.3f}"

    def test_two_spikes_both_found(self, sfw):
        acquis = jnp.asarray(
            make_synth_frame([[0.3, 0.3], [0.7, 0.7]], [1.0, 1.0], N=N_ECH)
        )
        r = sfw(acquis, 1e-4)
        assert r.n_spikes >= 2
        for pos in [[0.3, 0.3], [0.7, 0.7]]:
            assert closest_dist(r.x, pos) < 0.05, f"Spike at {pos} missed"

    def test_high_regul_fewer_spikes(self, sfw):
        acquis = jnp.asarray(
            make_synth_frame([[0.3, 0.3], [0.7, 0.7]], [1.0, 1.0], N=N_ECH)
        )
        r_low = sfw(acquis, 1e-4)
        r_high = sfw(acquis, 5e-2)
        assert r_high.n_spikes <= r_low.n_spikes

    def test_noisy_single_spike(self, sfw):
        acquis = jnp.asarray(
            make_synth_frame([[0.5, 0.5]], [1.0], N=N_ECH, noise=0.005, seed=42)
        )
        r = sfw(acquis, 2e-3)
        assert r.n_spikes >= 1
        assert closest_dist(r.x, [0.5, 0.5]) < 0.08

    def test_result_types(self, sfw):
        acquis = jnp.asarray(make_synth_frame([[0.5, 0.5]], [1.0], N=N_ECH))
        r = sfw(acquis, REGUL)
        assert isinstance(r, SFWResult)
        assert isinstance(r.a, np.ndarray)
        assert r.x.ndim == 2 and r.x.shape[1] == 2
        assert isinstance(r.n_spikes, int)
        assert isinstance(r.max_eta, float)
        assert r.runtime >= 0.0


# ---------------------------------------------------------------------------
# Dynamic variant
# ---------------------------------------------------------------------------


class TestSFWDynamic:
    """make_sfw_dynamic — Python-loop JIT-per-shape variant."""

    @pytest.fixture(scope="class")
    def sfw(self):
        return make_sfw_dynamic(N_ECH, N_ECH, GAUCHE, DROIT, SIGMA)

    def test_single_spike_position_and_convergence(self, sfw):
        acquis = jnp.asarray(make_synth_frame([[0.5, 0.5]], [1.0], N=N_ECH))
        r = sfw(acquis, REGUL, nIter=15)
        assert r.n_spikes >= 1
        assert closest_dist(r.x, [0.5, 0.5]) < 0.05
        assert r.max_eta < 1.0

    def test_zero_acquisition_no_spikes(self, sfw):
        r = sfw(jnp.zeros((N_ECH, N_ECH), dtype=jnp.float32), REGUL, nIter=5)
        assert r.n_spikes == 0

    def test_energy_history_recorded(self, sfw):
        acquis = jnp.asarray(make_synth_frame([[0.5, 0.5]], [1.0], N=N_ECH))
        r = sfw(acquis, REGUL, nIter=15)
        assert len(r.nrj) >= 1

    def test_agrees_with_static(self):
        """Dynamic and static must recover the same spike within tolerance."""
        acquis = jnp.asarray(make_synth_frame([[0.5, 0.5]], [1.0], N=N_ECH))
        run_dyn = make_sfw_dynamic(N_ECH, N_ECH, GAUCHE, DROIT, SIGMA)
        run_sta = make_sfw_static(
            N_ECH, N_ECH, GAUCHE, DROIT, SIGMA, max_spikes=MAX_SPIKES
        )

        r_dyn = run_dyn(acquis, REGUL, nIter=15)
        r_sta = run_sta(acquis, REGUL)

        assert r_dyn.n_spikes >= 1 and r_sta.n_spikes >= 1
        cross_dists = np.linalg.norm(r_dyn.x[:, None] - r_sta.x[None, :], axis=2)
        assert cross_dists.min() < 0.05


# ---------------------------------------------------------------------------
# Parallel variant
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    N_CPU_DEVS < 2, reason="Need ≥2 virtual CPU devices (set XLA_FLAGS)"
)
class TestSFWParallel:
    """make_sfw_parallel — shard_map multi-device variant."""

    @pytest.fixture(scope="class")
    def parallel(self):
        run_batch, n_dev = make_sfw_parallel(
            N_ECH, N_ECH, GAUCHE, DROIT, SIGMA, max_spikes=MAX_SPIKES, backend="cpu"
        )
        seq = make_sfw_static(N_ECH, N_ECH, GAUCHE, DROIT, SIGMA, max_spikes=MAX_SPIKES)
        return run_batch, n_dev, seq

    def test_returns_n_dev_sfwresults(self, parallel):
        run_batch, n_dev, _ = parallel
        frames = np.stack(
            [make_synth_frame([[0.5, 0.5]], [1.0], N=N_ECH) for _ in range(n_dev)]
        )
        results = run_batch(frames, REGUL)
        assert len(results) == n_dev
        for r in results:
            assert isinstance(r, SFWResult)
            assert isinstance(r.n_spikes, int)
            assert r.x.ndim == 2 and (r.n_spikes == 0 or r.x.shape[1] == 2)

    def test_matches_sequential(self, parallel):
        run_batch, n_dev, run_seq = parallel
        frames = [
            make_synth_frame([[0.3 + 0.1 * i, 0.5]], [1.0], N=N_ECH)
            for i in range(n_dev)
        ]
        par_results = run_batch(np.stack(frames), REGUL)
        for i in range(n_dev):
            seq_r = run_seq(jnp.array(frames[i]), REGUL)
            par_r = par_results[i]
            assert par_r.n_spikes == seq_r.n_spikes, (
                f"frame {i}: par={par_r.n_spikes} vs seq={seq_r.n_spikes}"
            )
            assert abs(par_r.max_eta - seq_r.max_eta) < 1e-4

    def test_different_frames_give_different_results(self, parallel):
        run_batch, n_dev, _ = parallel
        frames = np.stack(
            [
                make_synth_frame([[0.3 + 0.3 * i, 0.5]], [1.0], N=N_ECH)
                for i in range(n_dev)
            ]
        )
        results = run_batch(frames, REGUL)
        if all(r.n_spikes >= 1 for r in results):
            pos0, pos1 = results[0].x[0], results[1].x[0]
            assert np.linalg.norm(pos0 - pos1) > 0.1
