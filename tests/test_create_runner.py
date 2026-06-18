"""Tests for the public ``sfw.create_runner`` factory.

This is the documented entrypoint for getting a per-frame runner. We exercise
the C++ backend round-trip, the unknown-backend error, and cpp kwarg forwarding.
"""

from __future__ import annotations

import numpy as np
import pytest

import sfw

from _helpers import DROIT, GAUCHE, N_ECH, SIGMA, closest_dist, make_synth_frame


REGUL = 5e-4


def _cpp_available():
    return getattr(sfw, "_CPP_AVAILABLE", False)


def _ceres_available():
    return getattr(sfw, "_CERES_AVAILABLE", False)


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


@pytest.mark.skipif(not _ceres_available(), reason="Ceres backend not built")
def test_ceres_runner_recovers_single_spike():
    run = sfw.create_runner(
        N_ECH, N_ECH, GAUCHE, DROIT, SIGMA, backend="ceres", max_spikes=8
    )
    acquis = make_synth_frame([[0.4, 0.6]], [1.0]).astype(np.float64)
    res = run(acquis, REGUL)
    assert res.n_spikes >= 1
    assert closest_dist(np.array(res.x).reshape(-1, 2), [0.4, 0.6]) < 3.0 / N_ECH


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
