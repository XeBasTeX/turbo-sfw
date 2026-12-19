"""The public Python API: result types, options, PSFs, units and rendering."""

from __future__ import annotations

import pickle

import numpy as np
import pytest
from _helpers import PEDESTAL_TRUTH, closest_dist, pedestal_stack

import sfw
from sfw._backends import ceres_available

N = 32
PSF = sfw.GaussianPSF(1.5)


def _spot(row: float, col: float, *, shape=(N, N), amp: float = 1.0) -> np.ndarray:
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    return amp * np.exp(-((yy - row) ** 2 + (xx - col) ** 2) / (2 * 1.5**2))


needs_ceres = pytest.mark.skipif(
    not ceres_available(), reason="Ceres backend not built"
)


# ── Grid positions ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("shape", [(32, 32), (24, 40), (40, 24)])
@pytest.mark.parametrize("grid", [sfw.Grid.unit(32), sfw.Grid(origin=-3.0, pitch=0.1)])
def test_grid_pixel_round_trip(grid, shape):
    px = np.array([[0.0, 0.0], [shape[0] - 1, shape[1] - 1], [3.25, 7.5]])
    np.testing.assert_allclose(grid.to_pixels(grid.from_pixels(px, shape), shape), px)


def test_grid_to_pixels_maps_the_last_column_to_droit():
    grid = sfw.Grid.unit(N)
    np.testing.assert_allclose(grid.to_pixels([[0.0, 1.0]], (N, N)), [[0.0, N - 1]])


# ── Reconstruction ───────────────────────────────────────────────────────────


@needs_ceres
def test_reconstruction_is_backend_independent_and_picklable():
    frame = _spot(10.0, 20.0)
    recs = {
        b: sfw.create_runner(sfw.Grid.unit(N), PSF, backend=b)(frame, 1e-3)
        for b in ("cpp", "ceres")
    }
    for rec in recs.values():
        assert type(rec) is sfw.Reconstruction
        assert rec.positions.shape == (rec.n_spikes, 2)
        assert rec.shape == (N, N)
        assert rec.converged
        np.testing.assert_allclose(rec.to_pixels()[0], [10.0, 20.0], atol=0.05)
        clone = pickle.loads(pickle.dumps(rec))
        np.testing.assert_array_equal(clone.positions, rec.positions)
        assert clone.grid == rec.grid


def test_reconstruction_arrays_are_read_only():
    rec = sfw.create_runner(sfw.Grid.unit(N), PSF)(_spot(10, 20), 1e-3)
    with pytest.raises(ValueError):
        rec.a[0] = 0.0


def test_in_frame_marks_atoms_outside_the_pixels():
    grid = sfw.Grid.unit(N)
    px = np.array([[-0.6, 5.0], [-0.4, 5.0], [10.0, N - 0.51], [10.0, N - 0.5]])
    rec = sfw.Reconstruction(
        a=np.ones(4),
        positions=grid.from_pixels(px, (N, N)),
        grid=grid,
        shape=(N, N),
        stop_reason="stalled",
    )
    np.testing.assert_array_equal(rec.in_frame(), [False, True, True, False])
    kept = rec.cropped()
    np.testing.assert_allclose(kept.to_pixels(), px[1:3], atol=1e-9)


def test_stack_pipeline_keeps_only_in_frame_detections():
    """A source half a pixel outside the frame is not reported."""
    frames = np.stack([_spot(16.0, N + 0.5, amp=50.0) + _spot(10.0, 10.0, amp=50.0)])
    rec = sfw.reconstruct_stack(frames, PSF, n_threads=1)
    px = rec.to_pixels()
    assert np.all((px >= -0.5) & (px < N - 0.5))
    assert closest_dist(px, [10.0, 10.0]) < 0.1


# ── Runner and options ───────────────────────────────────────────────────────


def test_runner_batch_matches_single_frames():
    run = sfw.create_runner(sfw.Grid.unit(N), PSF)
    frames = np.stack([_spot(10, 20), _spot(16.5, 8.25)])
    batch = run.run_batch(frames, [1e-3, 1e-3], n_threads=2)
    for frame, rec in zip(frames, batch, strict=True):
        np.testing.assert_allclose(rec.positions, run(frame, 1e-3).positions)


def test_float_psf_is_a_width_in_grid_units():
    grid = sfw.Grid.unit(N)
    frame = _spot(10, 20)
    by_px = sfw.create_runner(grid, PSF)(frame, 1e-3)
    by_grid = sfw.create_runner(grid, grid.sigma_from_px(1.5, N))(frame, 1e-3)
    np.testing.assert_allclose(by_px.positions, by_grid.positions)


@needs_ceres
def test_options_apply_to_both_backends():
    options = sfw.SolverOptions(lbfgs_maxiter=20, merge_dist_px=1.0, tol=1e-6)
    for backend in ("cpp", "ceres"):
        rec = sfw.create_runner(
            sfw.Grid.unit(N), PSF, backend=backend, options=options
        )(_spot(10, 20), 1e-3)
        assert rec.n_spikes == 1


@pytest.mark.parametrize(
    ("backend", "options", "match"),
    [
        ("cpp", sfw.SolverOptions(lbfgs_memory=5), "fixed at 10"),
        pytest.param(
            "ceres", sfw.SolverOptions(dtype="float32"), "float32", marks=needs_ceres
        ),
        ("cpp", sfw.SolverOptions(line_search="cubic"), "line_search"),
        pytest.param(
            "ceres",
            sfw.SolverOptions(line_search="hager_zhang"),
            "line_search",
            marks=needs_ceres,
        ),
    ],
)
def test_options_one_backend_cannot_honour_are_rejected(backend, options, match):
    with pytest.raises(ValueError, match=match):
        sfw.create_runner(sfw.Grid.unit(N), PSF, backend=backend, options=options)


def test_float32_is_single_frame_only():
    run = sfw.create_runner(
        sfw.Grid.unit(N), PSF, options=sfw.SolverOptions(dtype="float32")
    )
    assert run(_spot(10, 20), 1e-3).n_spikes == 1
    with pytest.raises(ValueError, match="single-frame"):
        run.run_batch(_spot(10, 20)[None], [1e-3])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"lbfgs_maxiter": -1},
        {"tol": -1.0},
        {"merge_dist_px": np.nan},
        {"lbfgs_memory": 0},
    ],
)
def test_invalid_options_are_rejected(kwargs):
    with pytest.raises(ValueError):
        sfw.SolverOptions(**kwargs)


def test_extension_rejects_options_of_the_other_backend():
    from sfw import _cpp_sfw

    with pytest.raises(TypeError, match="line_search_interpolation"):
        _cpp_sfw.run_sfw(_spot(10, 20), 1e-3, line_search_interpolation="CUBIC")


def test_amplitude_optimizer_recovers_the_amplitude():
    grid = sfw.Grid.unit(N)
    frame = sfw.create_runner(grid, PSF)(_spot(10, 20, amp=2.0), 1e-3)
    opt = sfw.create_amplitude_optimizer(grid, PSF, nonneg=True)
    a, loss = opt(_spot(10, 20, amp=2.0), frame.positions, 1e-3)
    # SFW's amplitude comes out of the joint step, so it is only near the
    # convex optimum at those positions.
    np.testing.assert_allclose(a, frame.a, rtol=1e-2)
    assert loss >= 0.0


# ── Pipeline units ───────────────────────────────────────────────────────────


def _significant(rec, frame=None):
    """Positions and amplitudes of atoms above 1e-4 of the strongest.

    Solves are only approximately invariant to scaling the data: an atom of
    negligible amplitude can appear in one and not the other.
    """
    keep = rec.a > 1e-4 * rec.a.max()
    if frame is not None:
        keep &= rec.frame_idx == frame
    order = np.lexsort(rec.positions[keep].T[::-1])
    return rec.positions[keep][order], rec.a[keep][order]


def test_stack_results_are_in_data_units():
    """Scaling the data scales amplitudes and λ, not positions."""
    stack = pedestal_stack(n_frames=2)
    base = sfw.reconstruct_stack(stack, 0.03, n_threads=1)
    big = sfw.reconstruct_stack(stack * 50.0, 0.03, n_threads=1)
    np.testing.assert_allclose(big.reguls, 50.0 * base.reguls, rtol=1e-6)
    for f in range(2):
        pos_b, a_b = _significant(base, f)
        pos_g, a_g = _significant(big, f)
        np.testing.assert_allclose(pos_g, pos_b, atol=1e-3)  # < 0.1 px
        np.testing.assert_allclose(a_g, 50.0 * a_b, rtol=2e-2)


def test_prepare_frame_and_runner_reproduce_the_pipeline():
    stack = pedestal_stack(n_frames=1)
    rec = sfw.reconstruct_stack(stack, 0.03, n_threads=1)
    sub, regul = sfw.prepare_frame(stack[0], psf=0.03)
    assert regul == pytest.approx(rec.reguls[0], rel=1e-9)
    single = sfw.create_runner(sfw.Grid.unit(stack.shape[2]), 0.03)(sub, regul)
    single_stack = sfw.StackReconstruction.from_results(
        [single.cropped()], np.array([regul])
    )
    pos_s, a_s = _significant(single_stack)
    pos_p, a_p = _significant(rec)
    np.testing.assert_allclose(pos_s, pos_p, atol=1e-3)
    np.testing.assert_allclose(a_s, a_p, rtol=2e-2)


def test_results_report_the_regul_they_were_solved_with():
    stack = pedestal_stack(n_frames=2)
    rec = sfw.reconstruct_stack(stack, 0.03, n_threads=1)
    np.testing.assert_allclose([r.regul for r in rec.results], rec.reguls)

    run = sfw.create_runner(sfw.Grid.unit(stack.shape[2]), 0.03)
    assert run(_spot(10, 20), 1e-3).regul == 1e-3
    sub, lam = sfw.prepare_frame(stack[0], regul="certificate", psf=0.03)
    assert run(stack[0], "certificate").regul == pytest.approx(lam, rel=1e-12)
    batch = run.run_batch(np.stack([sub, sub]), [lam, 2 * lam], n_threads=1)
    assert [r.regul for r in batch] == [lam, 2 * lam]
    assert batch[0].scaled(10.0).regul == pytest.approx(10.0 * lam)


def test_prepare_frame_regul_modes():
    frame = pedestal_stack(n_frames=1)[0]
    sub, lam = sfw.prepare_frame(frame, regul=0.05)
    np.testing.assert_array_equal(sub, sfw.prepare_frame(frame)[0])
    assert lam == 0.05
    with pytest.raises(ValueError, match="either"):
        sfw.prepare_frame(frame, 3.0, regul=0.05)
    with pytest.raises(ValueError, match="lambda_scale"):
        sfw.prepare_frame(frame, -1.0)


def test_prepare_frame_points_a_method_name_to_regul():
    frame = pedestal_stack(n_frames=1)[0]
    with pytest.raises(TypeError, match="regul='certificate'"):
        sfw.prepare_frame(frame, "certificate", psf=PSF)  # ty: ignore[invalid-argument-type]


def test_fixed_regul_overrides_lambda_scale():
    stack = pedestal_stack(n_frames=2)
    rec = sfw.reconstruct_stack(stack, 0.03, regul=0.05, n_threads=1)
    np.testing.assert_allclose(rec.reguls, 0.05)
    for position in PEDESTAL_TRUTH:
        assert closest_dist(rec.positions[rec.frame_idx == 0], position) < 1.5 / 63
    with pytest.raises(ValueError, match="either"):
        sfw.reconstruct_stack(stack, 0.03, regul=0.05, lambda_scale=3.0)


# ── Rendering ────────────────────────────────────────────────────────────────


def test_splat_accepts_every_result_type():
    stack = np.stack([_spot(10, 20), _spot(16, 8)])
    rec = sfw.reconstruct_stack(stack, PSF, n_threads=1)
    by_stack = sfw.render.splat(rec, sigma_px=0.3, upsample=2)
    by_list = sfw.render.splat(rec.results, sigma_px=0.3, upsample=2)
    single = sfw.render.splat(rec.results[0], sigma_px=0.3, upsample=2)
    assert by_stack.shape == (2, 2 * N, 2 * N)
    np.testing.assert_array_equal(by_stack, by_list)
    np.testing.assert_array_equal(by_stack[0], single)
    # Each splat sums to its atom's amplitude.
    np.testing.assert_allclose(
        by_stack.sum(axis=(1, 2)), [r.a.sum() for r in rec.results], rtol=1e-4
    )


@pytest.mark.parametrize("q", [2, 4])
def test_splat_peak_lands_on_the_source_pixel(q):
    rec = sfw.create_runner(sfw.Grid.unit(N), PSF)(_spot(N - 3, N - 4), 1e-3)
    img = sfw.render.splat(rec, sigma_px=0.2, upsample=q)
    peak = np.array(np.unravel_index(np.argmax(img), img.shape))
    size = np.array(sfw.render.upsampled_pixel_size(rec.shape, q))
    np.testing.assert_allclose(peak * size, [N - 3, N - 4], atol=size.max())


def test_splat_rejects_mixed_shapes():
    run = sfw.create_runner(sfw.Grid.unit(N), PSF)
    a = run(_spot(10, 20), 1e-3)
    b = run(_spot(10, 20, shape=(N, 2 * N)), 1e-3)
    with pytest.raises(ValueError, match="one grid"):
        sfw.render.splat([a, b], sigma_px=0.3)


# ── Package surface ──────────────────────────────────────────────────────────


def test_astro_is_loaded_lazily():
    import subprocess
    import sys

    code = "import sys, sfw; assert 'sfw.astro' not in sys.modules; sfw.astro; assert 'sfw.astro' in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)  # nosec B603
