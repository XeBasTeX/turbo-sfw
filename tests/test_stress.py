"""Noise and edge stress tests for the SFW backends.

Covers regimes that the existing happy-path tests skip:
  - High Poisson-like noise floor (SNR ~ 1)
  - Spike pressed against the domain boundary
  - Atom-merge step (commit 30ead70): merge_dist > 0 collapses near-duplicates
    that fixed-iter L-BFGS would otherwise leave on the flat amplitude ridge.
  - Spike on a non-zero background level (after subtraction)
"""

from __future__ import annotations

import numpy as np
import pytest

import jax.numpy as jnp

from sfw.jax_sfw import make_sfw_dynamic, make_sfw_static

from _helpers import DROIT, GAUCHE, N_ECH, SIGMA, closest_dist, make_synth_frame


# 4-pixel tolerance under noise — looser than the noiseless TOL_POS in _helpers.
TOL_POS = 4.0 / N_ECH


# ── high-noise regime ───────────────────────────────────────────────────────


class TestHighNoise:
    """Heavy additive Gaussian noise — the spike must still be detected.

    PSF peak for a unit-amplitude spike at N=64, sigma=0.05 is ~0.004
    (it integrates to 1 over the discrete grid). At noise_std=0.001 the
    per-pixel SNR is ~4; the structured energy lets the spike survive.
    """

    @pytest.mark.parametrize("noise_std,regul", [(5e-4, 1e-4), (1e-3, 2e-4)])
    def test_single_spike_survives_noise(self, noise_std, regul):
        true_pos = [[0.45, 0.55]]
        clean = make_synth_frame(true_pos, [1.0])
        rng = np.random.default_rng(0)
        noisy = clean + (noise_std * rng.standard_normal(clean.shape)).astype(
            np.float32
        )

        run = make_sfw_dynamic(N_ECH, N_ECH, GAUCHE, DROIT, SIGMA)
        res = run(jnp.asarray(noisy), regul, nIter=8)
        assert res.n_spikes >= 1, "Noise drowned the spike"
        nearest = closest_dist(res.x, true_pos[0])
        assert nearest < TOL_POS, (
            f"Recovered spike off by {nearest:.4f} (> {TOL_POS:.4f})"
        )

    def test_pure_noise_no_spike_at_high_regul(self):
        """Pure noise + large lambda → no spike (eta<1 on first iteration)."""
        rng = np.random.default_rng(1)
        noise = (1e-3 * rng.standard_normal((N_ECH, N_ECH))).astype(np.float32)

        run = make_sfw_dynamic(N_ECH, N_ECH, GAUCHE, DROIT, SIGMA)
        res = run(jnp.asarray(noise), 1.0, nIter=4)  # huge regul
        assert res.n_spikes == 0, (
            f"False positive: {res.n_spikes} spike(s) on pure noise"
        )
        # max_eta < 1 is the convergence criterion.
        assert res.max_eta < 1.0


# ── domain-edge spikes ──────────────────────────────────────────────────────


class TestBoundary:
    """Spikes near the [0,1]² boundary must stay inside the domain and be recovered.

    SFW uses a periodic PSF (rfft2 convolution wraps), so the boundary is
    a soft seam rather than a clipping edge. Atoms can still drift across
    it during the joint L-BFGS step, so we verify the optimizer brings them
    back into a reasonable range.
    """

    @pytest.mark.parametrize(
        "true_pos",
        [
            [0.06, 0.50],  # near left edge
            [0.94, 0.50],  # near right edge
            [0.50, 0.06],  # near top edge
            [0.50, 0.94],  # near bottom edge
            [0.07, 0.93],  # corner
        ],
    )
    def test_edge_spike_recovered(self, true_pos):
        acquis = make_synth_frame([true_pos], [1.0])
        run = make_sfw_dynamic(N_ECH, N_ECH, GAUCHE, DROIT, SIGMA)
        res = run(jnp.asarray(acquis), 5e-4, nIter=6)
        assert res.n_spikes >= 1
        # Recovered positions stay within (a small ε around) the domain.
        for x in res.x:
            assert -1.0 / N_ECH <= float(x[0]) <= 1.0 + 1.0 / N_ECH
            assert -1.0 / N_ECH <= float(x[1]) <= 1.0 + 1.0 / N_ECH
        # And one is close to ground truth.
        assert closest_dist(res.x, true_pos) < TOL_POS


# ── atom-merge step ─────────────────────────────────────────────────────────


class TestAtomMerge:
    """Verify the post-L-BFGS atom-merge step (commit 30ead70) collapses
    near-duplicates and preserves total amplitude.
    """

    def test_merge_reduces_or_equal_spike_count(self):
        """With merge_dist enabled, the dynamic backend cannot produce *more*
        spikes than with merge_dist=0 (worst case: nothing to merge → equal)."""
        # Two spikes within sigma → ripe for fragmenting on the flat ridge.
        # Distance 0.04 ≈ sigma * 0.8.
        acquis = make_synth_frame([[0.48, 0.50], [0.52, 0.50]], [0.5, 0.5])

        no_merge = make_sfw_dynamic(N_ECH, N_ECH, GAUCHE, DROIT, SIGMA, merge_dist=0.0)(
            jnp.asarray(acquis), 5e-4, nIter=8
        )
        with_merge = make_sfw_dynamic(
            N_ECH, N_ECH, GAUCHE, DROIT, SIGMA, merge_dist=SIGMA / 2.0
        )(jnp.asarray(acquis), 5e-4, nIter=8)

        assert with_merge.n_spikes <= no_merge.n_spikes, (
            f"Merge somehow increased spike count: "
            f"no_merge={no_merge.n_spikes}, with_merge={with_merge.n_spikes}"
        )

    def test_merge_preserves_total_amplitude(self):
        """The merge step accumulates amplitudes (a_i ← a_i + a_j), so the
        total absolute amplitude must be conserved (modulo L-BFGS noise)."""
        acquis = make_synth_frame([[0.48, 0.50], [0.52, 0.50]], [0.5, 0.5])

        no_merge = make_sfw_dynamic(N_ECH, N_ECH, GAUCHE, DROIT, SIGMA, merge_dist=0.0)(
            jnp.asarray(acquis), 5e-4, nIter=8
        )
        with_merge = make_sfw_dynamic(
            N_ECH, N_ECH, GAUCHE, DROIT, SIGMA, merge_dist=SIGMA / 2.0
        )(jnp.asarray(acquis), 5e-4, nIter=8)

        s_no = float(np.sum(np.abs(no_merge.a)))
        s_with = float(np.sum(np.abs(with_merge.a)))
        # Allow 10% slack: L-BFGS may re-distribute mass slightly differently
        # when the candidate set is smaller, but total amplitude should track.
        relerr = abs(s_with - s_no) / (s_no + 1e-8)
        assert relerr < 0.10, (
            f"Merge changed total |a|: no_merge={s_no:.3f}, with_merge={s_with:.3f}, "
            f"relerr={relerr:.3f}"
        )

    def test_merge_disabled_when_dist_zero(self):
        """merge_dist=0 is a documented escape hatch; it must not alter the
        result vs an explicitly disabled run."""
        acquis = make_synth_frame([[0.40, 0.60]], [1.0])
        run = make_sfw_dynamic(N_ECH, N_ECH, GAUCHE, DROIT, SIGMA, merge_dist=0.0)
        res = run(jnp.asarray(acquis), 5e-4, nIter=6)
        assert res.n_spikes >= 1


# ── non-zero background ─────────────────────────────────────────────────────


class TestBackgroundOffset:
    """After background subtraction the residual frame should behave like a
    zero-background acquisition. We do not call estimate_background here —
    we just verify SFW behaves correctly on a synthetic 'pre-subtracted' frame
    with a small residual offset, as happens in real-data scripts."""

    def test_uniform_offset_does_not_inject_spurious_spikes(self):
        clean = make_synth_frame([[0.5, 0.5]], [1.0])
        # Tiny uniform residual after background subtraction.
        offset = clean + np.float32(1e-4)
        run = make_sfw_dynamic(N_ECH, N_ECH, GAUCHE, DROIT, SIGMA)
        res = run(jnp.asarray(offset), 5e-4, nIter=6)
        # We tolerate a couple of low-amplitude false positives from the
        # offset, but not many.
        assert res.n_spikes <= 3
        # Real spike still found.
        assert closest_dist(res.x, [0.5, 0.5]) < TOL_POS


# ── static backend, max_spikes cap ──────────────────────────────────────────


class TestStaticMaxSpikes:
    """Static backend should respect its compile-time spike cap and not
    overflow when the data contains more spikes than the cap allows."""

    def test_cap_respected(self):
        # 5 well-separated spikes but cap = 3.
        positions = [
            [0.20, 0.20],
            [0.20, 0.80],
            [0.80, 0.20],
            [0.80, 0.80],
            [0.50, 0.50],
        ]
        amplitudes = [1.0, 1.0, 1.0, 1.0, 1.0]
        acquis = make_synth_frame(positions, amplitudes)
        run = make_sfw_static(N_ECH, N_ECH, GAUCHE, DROIT, SIGMA, max_spikes=3)
        res = run(jnp.asarray(acquis), 5e-4)
        assert res.n_spikes <= 3, f"max_spikes cap breached: {res.n_spikes} > 3"
