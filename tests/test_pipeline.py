"""Tests for the shared stack pipeline (``sfw.reconstruct_stack``) and CLI on it."""

from __future__ import annotations

import numpy as np
import pytest
from _helpers import PEDESTAL_TRUTH as TRUTH
from _helpers import closest_dist, pedestal_stack

import sfw

SIGMA = 0.03


def test_background_pedestal_is_not_fitted_with_atoms():
    """Regression: an unsubtracted pedestal produced ~150 atoms per frame."""
    rec = sfw.reconstruct_stack(pedestal_stack(), SIGMA, n_threads=1)
    counts = np.bincount(rec.frame_idx, minlength=4)
    assert np.all(counts >= 3) and np.all(counts <= 5), counts
    for f in range(4):
        for position in TRUTH:
            assert closest_dist(rec.positions[rec.frame_idx == f], position) < 1.0 / 63


def test_result_is_consistent_and_ordered():
    stack = pedestal_stack(n_frames=3)
    rec = sfw.reconstruct_stack(stack, SIGMA, n_threads=2)
    assert len(rec.a) == len(rec.positions) == len(rec.frame_idx)
    assert rec.positions.shape[1] == 2
    assert np.all(np.diff(rec.frame_idx) >= 0)
    assert len(rec.results) == len(rec.reguls) == 3
    assert sum(rec.stop_reasons.values()) == 3


def test_batching_does_not_change_the_result():
    stack = pedestal_stack(n_frames=5)
    one = sfw.reconstruct_stack(stack, SIGMA, batch_size=1, n_threads=1)
    many = sfw.reconstruct_stack(stack, SIGMA, batch_size=5, n_threads=1)
    np.testing.assert_array_equal(one.frame_idx, many.frame_idx)
    np.testing.assert_array_equal(one.positions, many.positions)


def test_thread_count_does_not_change_the_result():
    # Bit for bit: each thread plans its own FFTs, and FFTW_ESTIMATE gives
    # every thread (and every run) the same plan.
    stack = pedestal_stack(n_frames=6)
    serial = sfw.reconstruct_stack(stack, SIGMA, n_threads=1)
    parallel = sfw.reconstruct_stack(stack, SIGMA, n_threads=4)
    np.testing.assert_array_equal(serial.frame_idx, parallel.frame_idx)
    np.testing.assert_array_equal(serial.positions, parallel.positions)
    np.testing.assert_array_equal(serial.a, parallel.a)


def test_iterator_yields_contiguous_batches():
    stack = pedestal_stack(n_frames=5)
    batches = list(sfw.iter_reconstruct_stack(stack, SIGMA, batch_size=2, n_threads=1))
    assert [b.start for b in batches] == [0, 2, 4]
    assert [len(b.results) for b in batches] == [2, 2, 1]


def test_single_frame_is_accepted():
    rec = sfw.reconstruct_stack(pedestal_stack(n_frames=1)[0], SIGMA, n_threads=1)
    assert len(rec.results) == 1
    assert rec.frame_idx.max() == 0


def test_blank_frame_yields_no_atoms():
    """A frame with no measurable noise must not abort the whole stack."""
    stack = pedestal_stack(n_frames=2)
    stack[1] = 300.0
    rec = sfw.reconstruct_stack(stack, SIGMA, n_threads=1)
    assert np.all(rec.frame_idx == 0)
    assert rec.results[1].stop_reason == "certificate"


def test_lambda_scale_controls_sparsity():
    stack = pedestal_stack(n_frames=2)
    low = sfw.reconstruct_stack(stack, SIGMA, lambda_scale=1.0, n_threads=1)
    high = sfw.reconstruct_stack(stack, SIGMA, lambda_scale=1e4, n_threads=1)
    assert len(high.a) < len(low.a)
    np.testing.assert_allclose(high.reguls, 1e4 * low.reguls)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"batch_size": 0}, "batch_size"),
        ({"lambda_scale": 0.0}, "lambda_scale"),
        ({"backend": "nope"}, "backend"),
    ],
)
def test_rejects_invalid_options(kwargs, match):
    with pytest.raises(ValueError, match=match):
        sfw.reconstruct_stack(pedestal_stack(n_frames=1), SIGMA, **kwargs)


def test_rejects_wrong_dimensions():
    with pytest.raises(ValueError, match="2D or 3D"):
        sfw.reconstruct_stack(np.zeros((2, 2, 8, 8)), SIGMA)


def test_explicit_scale_matches_the_stack_maximum():
    """Passing the known maximum (as the CLI does) must not change the result."""
    stack = pedestal_stack(n_frames=3)
    default = sfw.reconstruct_stack(stack, SIGMA, n_threads=1)
    given = sfw.reconstruct_stack(stack, SIGMA, n_threads=1, scale=float(np.max(stack)))
    np.testing.assert_allclose(default.positions, given.positions)
    np.testing.assert_allclose(default.a, given.a)


def test_rejects_non_finite_scale():
    with pytest.raises(ValueError, match="scale"):
        sfw.reconstruct_stack(pedestal_stack(n_frames=1), SIGMA, scale=np.nan)
