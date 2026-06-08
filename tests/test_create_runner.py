"""Tests for the public ``sfw.create_runner`` factory.

This is the documented entrypoint for getting a per-frame runner regardless
of backend. We exercise all three backends, the unknown-backend error, and
verify cpp kwarg forwarding.
"""

from __future__ import annotations

import numpy as np
import pytest

import sfw

from _helpers import DROIT, GAUCHE, N_ECH, SIGMA, closest_dist, make_synth_frame


REGUL = 5e-4


def _cpp_available():
    return getattr(sfw, "_CPP_AVAILABLE", False)


# ── error paths ──────────────────────────────────────────────────────────────


def test_unknown_backend_raises():
    with pytest.raises(ValueError, match="backend"):
        sfw.create_runner(N_ECH, N_ECH, GAUCHE, DROIT, SIGMA, backend="nope")


# ── backend round-trip ───────────────────────────────────────────────────────


@pytest.mark.skipif(not _cpp_available(), reason="C++ backend not built")
def test_cpp_runner_recovers_single_spike():
    run = sfw.create_runner(
        N_ECH, N_ECH, GAUCHE, DROIT, SIGMA, backend="cpp", max_spikes=8
    )
    acquis = make_synth_frame([[0.4, 0.6]], [1.0])
    res = run(acquis, REGUL)
    assert res.n_spikes >= 1
    assert closest_dist(np.array(res.x).reshape(-1, 2), [0.4, 0.6]) < 3.0 / N_ECH


def test_jax_runner_recovers_single_spike():
    run = sfw.create_runner(
        N_ECH, N_ECH, GAUCHE, DROIT, SIGMA, backend="jax", max_spikes=10
    )
    import jax.numpy as jnp

    acquis = jnp.asarray(make_synth_frame([[0.4, 0.6]], [1.0]))
    res = run(acquis, REGUL)
    assert res.n_spikes >= 1
    assert closest_dist(res.x, [0.4, 0.6]) < 3.0 / N_ECH


def test_torch_runner_returns_three_tuple():
    """Torch backend wraps SFW; verify the contract is forwarded unchanged."""
    import torch

    from sfw.torch_sfw import Mesure2D

    run = sfw.create_runner(
        N_ECH, N_ECH, GAUCHE, DROIT, SIGMA, backend="torch", nIter=5
    )
    acquis = make_synth_frame([[0.5, 0.5]], [1.0])
    res = run(torch.from_numpy(acquis), REGUL)
    assert isinstance(res, tuple) and len(res) == 3
    m, nrj, max_eta = res
    assert isinstance(m, Mesure2D)
    assert isinstance(nrj, torch.Tensor)
    assert isinstance(max_eta, float)


# ── kwarg forwarding ────────────────────────────────────────────────────────


@pytest.mark.skipif(not _cpp_available(), reason="C++ backend not built")
def test_cpp_max_spikes_kwarg_respected():
    """Pass max_spikes=2 explicitly — the result must respect that cap.

    Note: the cpp branch of create_runner forwards ``max_spikes`` as the
    cpp ``nIter`` argument (each iteration adds one atom), so this also
    verifies that mapping stays in place.
    """
    run = sfw.create_runner(
        N_ECH, N_ECH, GAUCHE, DROIT, SIGMA, backend="cpp", max_spikes=2
    )
    # Five well-separated spikes — without the cap we'd see more than 2.
    positions = [[0.2, 0.2], [0.2, 0.8], [0.8, 0.2], [0.8, 0.8], [0.5, 0.5]]
    acquis = make_synth_frame(positions, [1.0] * 5)
    res = run(acquis, REGUL)
    assert res.n_spikes <= 2, f"max_spikes=2 breached: {res.n_spikes}"
