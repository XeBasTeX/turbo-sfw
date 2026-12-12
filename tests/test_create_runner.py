"""Tests for the public ``sfw.create_runner`` factory.

This is the documented entrypoint for getting a per-frame runner. We exercise
the C++ backend round-trip, the unknown-backend error, and cpp kwarg forwarding.
"""

from __future__ import annotations

import numpy as np
import pytest
from _helpers import DROIT, GAUCHE, N_ECH, SIGMA, make_synth_frame

import sfw
from sfw._backends import ceres_available, cpp_available

REGUL = 5e-4
GRID = sfw.Grid.from_bounds(GAUCHE, DROIT, N_ECH)


# ── error paths ──────────────────────────────────────────────────────────────


def test_unknown_backend_raises():
    with pytest.raises(ValueError, match="backend"):
        sfw.create_runner(GRID, SIGMA, backend="nope")  # ty: ignore[invalid-argument-type]


# ── kwarg forwarding ────────────────────────────────────────────────────────


FIVE_SPIKES = [[0.2, 0.2], [0.2, 0.8], [0.8, 0.2], [0.8, 0.8], [0.5, 0.5]]


@pytest.mark.skipif(not cpp_available(), reason="C++ backend not built")
def test_max_iter_caps_the_atoms():
    """``max_iter`` caps the SFW iterations, so the atoms (one per iteration).

    Five well-separated spikes are present, so a cap of 2 must yield exactly 2
    atoms (a runner returning nothing would also satisfy ``<= 2``), while a
    generous cap on the same frame recovers all five.
    """
    acquis = make_synth_frame(FIVE_SPIKES, [1.0] * 5)
    capped = sfw.create_runner(GRID, SIGMA, backend="cpp", max_iter=2)(acquis, REGUL)
    assert capped.n_spikes == 2
    assert capped.stop_reason == "max_iter"

    free = sfw.create_runner(GRID, SIGMA, backend="cpp", max_iter=20)(acquis, REGUL)
    assert free.n_spikes == 5


@pytest.mark.skipif(
    not (cpp_available() and ceres_available()), reason="both backends required"
)
def test_backends_agree_on_the_same_frame():
    """cppoptlib and Ceres use different optimisers but must reach the same
    solution: same atoms (within a fraction of a pixel), amplitudes and energy."""
    acquis = make_synth_frame(FIVE_SPIKES, [1.0] * 5, dtype=np.float64)
    results = {
        b: sfw.create_runner(GRID, SIGMA, backend=b, max_iter=20)(acquis, REGUL)
        for b in ("cpp", "ceres")
    }
    x_cpp, x_ceres = (results[b].positions for b in ("cpp", "ceres"))
    a_cpp, a_ceres = (np.asarray(results[b].a) for b in ("cpp", "ceres"))
    assert results["cpp"].n_spikes == results["ceres"].n_spikes == 5

    # Pair atoms by nearest neighbour (they are ~0.3 apart); the pairing must
    # be one-to-one and every pair within a tenth of a pixel.
    dist = np.linalg.norm(x_cpp[:, None] - x_ceres[None], axis=2)
    pair = dist.argmin(axis=1)
    assert sorted(pair) == list(range(5))
    assert dist[np.arange(5), pair].max() < 0.1 / N_ECH
    np.testing.assert_allclose(a_cpp, a_ceres[pair], atol=0.02)
    e_cpp, e_ceres = (results[b].energy[-1] for b in ("cpp", "ceres"))
    assert e_cpp == pytest.approx(e_ceres, abs=1e-3)
