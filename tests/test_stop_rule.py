"""Stopping behaviour and failure handling of the SFW outer loop, on both backends."""

from __future__ import annotations

import importlib
import importlib.util

import numpy as np
import pytest
from _helpers import closest_dist, make_synth_frame

SIGMA = 0.03


@pytest.fixture(
    params=["sfw._cpp_sfw", "sfw._cpp_sfw_ceres"], ids=["cppoptlib", "ceres"]
)
def mod(request):
    if importlib.util.find_spec(request.param) is None:
        pytest.skip(f"{request.param} extension not built")
    return importlib.import_module(request.param)


def _frame(positions, amplitudes):
    return make_synth_frame(positions, amplitudes, sigma=SIGMA, dtype=np.float64)


def test_negative_peak_does_not_block_a_positive_source(mod):
    """Regression: testing |eta| kept re-adding an atom on the negative peak."""
    pos = [[0.3, 0.3]]
    y = _frame(pos + [[0.7, 0.7]], [1.0, -1.0])
    res = mod.run_sfw(y, 1e-3, n_iter=50, sigma=SIGMA)
    assert res.n_spikes >= 1
    assert closest_dist(np.array(res.x).reshape(-1, 2), pos[0]) < 1.0 / 63


def test_purely_negative_frame_stops_immediately(mod):
    res = mod.run_sfw(-_frame([[0.5, 0.5]], [1.0]), 1e-3, n_iter=200, sigma=SIGMA)
    assert res.n_spikes == 0
    assert res.stop_reason == "certificate"
    assert res.max_eta <= 1.0
    assert len(res.energy) == 1


def test_large_regularisation_is_certified_empty(mod):
    res = mod.run_sfw(_frame([[0.5, 0.5]], [1.0]), 1e6, n_iter=10, sigma=SIGMA)
    assert res.n_spikes == 0
    assert res.stop_reason == "certificate"


def test_cap_is_reported(mod):
    positions = np.random.default_rng(1).uniform(0.1, 0.9, (8, 2))
    res = mod.run_sfw(_frame(positions, np.ones(8)), 1e-3, n_iter=3, sigma=SIGMA)
    assert res.stop_reason == "max_iter"
    assert len(res.energy) == 3


def test_zero_iterations_are_not_reported_as_converged(mod):
    res = mod.run_sfw(_frame([[0.5, 0.5]], [1.0]), 1e-3, n_iter=0, sigma=SIGMA)
    assert res.stop_reason == "max_iter"


def test_stalled_exit_ends_early_and_recovers_the_sources(mod):
    """On a solved frame, the loop must stop well before a generous cap."""
    positions = [[0.25, 0.25], [0.25, 0.75], [0.75, 0.5]]
    noise = 2e-4 * np.random.default_rng(0).standard_normal((64, 64))
    y = _frame(positions, np.ones(3)) + noise
    res = mod.run_sfw(y, 1e-3, n_iter=160, sigma=SIGMA)
    assert res.stop_reason in ("certificate", "stalled")
    assert len(res.energy) < 40
    x = np.array(res.x).reshape(-1, 2)
    for position in positions:
        assert closest_dist(x, position) < 1.0 / 63


@pytest.mark.parametrize("n_threads", [1, 2, 4])
def test_batch_worker_error_raises_instead_of_aborting(mod, n_threads):
    """Regression: an exception on a worker thread killed the interpreter."""
    batch = np.zeros((4, 16, 16))
    with pytest.raises(ValueError, match="non-negative"):
        mod.run_sfw_batch(
            batch,
            np.full(4, 1e-3),
            3,
            0.0,
            1.0,
            0.05,
            n_threads=n_threads,
            psf=-np.ones((5, 5)),
        )


def test_rejected_psf_leaves_the_solver_cache_usable(mod):
    """Regression: a failed PSF build left a stale key on a resized FFT plan."""
    pos = [[0.4, 0.6]]
    y = _frame(pos, [1.0])
    before = mod.run_sfw(y, 1e-3, n_iter=6, sigma=SIGMA)
    with pytest.raises(ValueError, match="non-negative"):
        mod.run_sfw(
            np.zeros((16, 16)), 1e-3, n_iter=1, sigma=SIGMA, psf=-np.ones((5, 5))
        )
    after = mod.run_sfw(y, 1e-3, n_iter=6, sigma=SIGMA)
    assert after.n_spikes == before.n_spikes
    np.testing.assert_allclose(after.x, before.x)


def test_source_is_recovered_on_either_fft_backend(mod):
    """A wrong inverse FFT (the old kissfft fallback) breaks the adjoint."""
    pos = [[0.4, 0.6]]
    y = _frame(pos, [1.0])
    res = mod.run_sfw(y, 1e-3, n_iter=6, sigma=SIGMA)
    assert closest_dist(np.array(res.x).reshape(-1, 2), pos[0]) < 0.5 / 63
