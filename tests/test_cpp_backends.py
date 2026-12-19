"""Parity + ground-truth tests for the C++ SFW backends.

Both backends (``sfw._cpp_sfw`` cppoptlib, ``sfw._cpp_sfw_ceres`` Ceres)
are parametrized through the ``backend`` fixture below. Modules not built
on this host are skipped automatically.

The two implementations differ in optimiser strategy (cppoptlib uses a Wolfe
line search, Ceres uses BISECTION + Wolfe-driven L-BFGS), so we check physical
correctness — positions close to ground truth, energy non-increasing — rather
than bitwise equality.
"""

from __future__ import annotations

import importlib
import importlib.util

import numpy as np
import pytest
from _helpers import (
    DROIT,
    GAUCHE,
    N_ECH,
    SIGMA,
    TOL_POS,
    closest_dist,
    make_synth_frame,
)

from sfw import Grid

REGUL = 5e-4


# ── backend matrix ───────────────────────────────────────────────────────────


def _import_backend(modname: str):
    if importlib.util.find_spec(modname) is None:
        pytest.skip(f"{modname} extension not built")
    return importlib.import_module(modname)


@pytest.fixture(
    params=[
        pytest.param(("sfw._cpp_sfw", np.float32), id="cppoptlib"),
        pytest.param(("sfw._cpp_sfw_ceres", np.float64), id="ceres"),
    ]
)
def backend(request):
    """(extension module, ndarray dtype) for each available backend."""
    modname, dtype = request.param
    mod = _import_backend(modname)
    return mod, dtype


# ── fixtures ─────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def one_spike():
    pos, amp = [[0.40, 0.60]], [1.0]
    return pos, amp


@pytest.fixture(scope="module")
def two_spikes():
    pos, amp = [[0.25, 0.30], [0.70, 0.65]], [0.8, 1.2]
    return pos, amp


# ── tests ────────────────────────────────────────────────────────────────────


class TestFFTRoundTrip:
    def test_large_regul_energy_matches_residual(self, backend):
        """At n_iter=1 with a large regul, no spike is added and energy = ½‖y‖²."""
        mod, dtype = backend
        rng = np.random.default_rng(0)
        y = rng.standard_normal((N_ECH, N_ECH)).astype(dtype)
        res = mod.run_sfw(y, 100.0, n_iter=1, gauche=GAUCHE, droit=DROIT, sigma=SIGMA)
        assert res.n_spikes == 0
        expected = 0.5 * float(np.sum(y.astype(np.float64) ** 2))
        assert abs(res.energy[0] - expected) / (expected + 1e-8) < 1e-4


@pytest.mark.parametrize("bad_regul", [0.0, -1.0, np.nan])
def test_run_sfw_rejects_invalid_regularisation(backend, bad_regul):
    mod, dtype = backend
    with pytest.raises(ValueError, match="regul"):
        mod.run_sfw(
            np.zeros((N_ECH, N_ECH), dtype=dtype),
            bad_regul,
            gauche=GAUCHE,
            droit=DROIT,
            sigma=SIGMA,
        )


def test_cpp_batch_rejects_empty_input():
    mod = _import_backend("sfw._cpp_sfw")
    with pytest.raises(ValueError, match="at least one"):
        mod.run_sfw_batch(
            np.zeros((0, N_ECH, N_ECH), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
            gauche=GAUCHE,
            droit=DROIT,
            sigma=SIGMA,
        )


class TestOneSpike:
    def test_energy_non_increasing(self, backend, one_spike):
        mod, dtype = backend
        pos, amp = one_spike
        acquis = make_synth_frame(pos, amp, dtype=dtype)
        res = mod.run_sfw(
            acquis, 0.05, n_iter=8, gauche=GAUCHE, droit=DROIT, sigma=SIGMA
        )
        nrj = res.energy
        assert len(nrj) >= 1
        for i in range(1, len(nrj)):
            assert nrj[i] <= nrj[i - 1] + 1e-3, (
                f"Energy increased: {nrj[i - 1]:.4e} -> {nrj[i]:.4e}"
            )

    def test_candidate_atom_is_placed_on_a_peak_pixel_centre(self, backend):
        """With the L-BFGS refinement disabled the atom stays where it was
        inserted: a spike on pixel (32, 32) is inserted at 32 / (N-1), the
        model's own pixel scale."""
        mod, dtype = backend
        acquis = make_synth_frame([[32 / (N_ECH - 1)] * 2], [1.0], dtype=dtype)
        res = mod.run_sfw(
            acquis,
            1e-4,
            n_iter=1,
            lbfgs_maxiter=0,
            gauche=GAUCHE,
            droit=DROIT,
            sigma=SIGMA,
        )
        assert res.n_spikes == 1
        np.testing.assert_allclose(
            res.x, [32 / (N_ECH - 1), 32 / (N_ECH - 1)], atol=1e-9
        )

    @pytest.mark.parametrize("true_px", [(20.3, 40.7), (50.6, 9.2), (5.5, 58.45)])
    def test_candidate_atom_is_placed_at_the_sub_pixel_peak(self, backend, true_px):
        """The insertion point is the certificate's sub-pixel maximum, not the
        peak pixel: within 0.15 px of the source before any refinement, and
        so the joint step starts close to it."""
        mod, dtype = backend
        pos = [[c / (N_ECH - 1) for c in true_px]]
        acquis = make_synth_frame(pos, [1.0], dtype=dtype)
        res = mod.run_sfw(
            acquis,
            1e-4,
            n_iter=1,
            lbfgs_maxiter=0,
            gauche=GAUCHE,
            droit=DROIT,
            sigma=SIGMA,
        )
        px = np.asarray(res.x, dtype=np.float64).reshape(-1, 2) * (N_ECH - 1)
        assert res.n_spikes == 1
        np.testing.assert_allclose(px[0], true_px, atol=0.15)


class TestTwoSpikes:
    def test_finds_both(self, backend, two_spikes):
        mod, dtype = backend
        pos, amp = two_spikes
        acquis = make_synth_frame(pos, amp, dtype=dtype)
        res = mod.run_sfw(
            acquis, REGUL, n_iter=10, gauche=GAUCHE, droit=DROIT, sigma=SIGMA
        )
        assert res.n_spikes >= 2
        x_arr = np.array(res.x).reshape(-1, 2)
        for gtp in pos:
            assert closest_dist(x_arr, gtp) < TOL_POS, (
                f"GT spike {gtp} not recovered within {TOL_POS:.4f}"
            )


# ── Input validation at the extension boundary ──────────────────────────────


class TestInputValidation:
    """The C++ entry points must reject malformed input with ValueError rather
    than reading out of bounds or silently producing garbage."""

    @pytest.mark.parametrize("bad_sigma", [0.0, -0.05, np.nan])
    def test_rejects_non_positive_sigma(self, backend, bad_sigma):
        mod, dtype = backend
        with pytest.raises(ValueError, match="sigma"):
            mod.run_sfw(
                np.zeros((N_ECH, N_ECH), dtype=dtype),
                1e-3,
                gauche=GAUCHE,
                droit=DROIT,
                sigma=bad_sigma,
            )

    @pytest.mark.parametrize("bad", [np.nan, np.inf])
    def test_rejects_non_finite_frame(self, backend, bad):
        mod, dtype = backend
        y = np.zeros((N_ECH, N_ECH), dtype=dtype)
        y[3, 4] = bad
        with pytest.raises(ValueError, match="finite"):
            mod.run_sfw(y, 1e-3, gauche=GAUCHE, droit=DROIT, sigma=SIGMA)

    @pytest.mark.parametrize("shape", [(63, 64), (64, 63)])
    def test_rejects_odd_frame_dimensions(self, backend, shape):
        mod, dtype = backend
        with pytest.raises(ValueError, match="even"):
            mod.run_sfw(
                np.zeros(shape, dtype=dtype),
                1e-3,
                gauche=GAUCHE,
                droit=DROIT,
                sigma=SIGMA,
            )

    @pytest.mark.parametrize(
        ("shape", "x"),
        [
            ((N_ECH, N_ECH), [[1.5, 0.5]]),
            # Atoms may sit a few pixels outside the frame (7 px for this
            # sigma), but not 19.
            ((N_ECH, N_ECH), [[0.5, -0.3]]),
            # Wide frame: the row axis spans only [0, 64/96], so a row of 0.8 is
            # inside [gauche, droit] yet outside the grid.
            ((64, 96), [[0.8, 0.5]]),
        ],
        ids=["row_past_droit", "col_below_gauche", "row_past_derived_bound"],
    )
    def test_rejects_positions_outside_the_grid(self, backend, shape, x):
        mod, dtype = backend
        with pytest.raises(ValueError, match="outside the grid"):
            mod.optimize_amplitudes(
                np.zeros(shape, dtype=dtype),
                np.asarray(x, dtype=dtype),
                1e-3,
                gauche=GAUCHE,
                droit=DROIT,
                sigma=SIGMA,
                dtype="float32" if dtype == np.float32 else "float64",
            )

    def test_rejects_mismatched_x_and_a0(self, backend):
        mod, dtype = backend
        kwargs = {
            "gauche": GAUCHE,
            "droit": DROIT,
            "sigma": SIGMA,
            "dtype": "float32" if dtype == np.float32 else "float64",
        }
        y = np.zeros((N_ECH, N_ECH), dtype=dtype)
        with pytest.raises(ValueError, match="shape"):
            mod.optimize_amplitudes(
                y, np.full((2, 3), 0.5, dtype=dtype), 1e-3, **kwargs
            )
        with pytest.raises(ValueError, match="a0"):
            mod.optimize_amplitudes(
                y,
                np.full((2, 2), 0.5, dtype=dtype),
                1e-3,
                a0=np.ones(3, dtype=dtype),
                **kwargs,
            )

    def test_batch_rejects_bad_reguls_and_frames(self, backend):
        mod, _ = backend
        frames = np.zeros((2, N_ECH, N_ECH), dtype=np.float64)
        with pytest.raises(ValueError, match="reguls"):
            mod.run_sfw_batch(frames, np.full(3, 1e-3), 3, GAUCHE, DROIT, SIGMA)
        frames[1, 2, 2] = np.nan
        with pytest.raises(ValueError, match="finite"):
            mod.run_sfw_batch(frames, np.full(2, 1e-3), 3, GAUCHE, DROIT, SIGMA)


# ── Ceres-only contract: float32 must raise ─────────────────────────────────


class TestCeresDtypeContract:
    """The Ceres backend only supports float64; float32 must be rejected."""

    def test_float32_raises_value_error(self):
        ceres = _import_backend("sfw._cpp_sfw_ceres")
        y = np.zeros((N_ECH, N_ECH), dtype=np.float64)
        with pytest.raises(ValueError):
            ceres.run_sfw(
                y,
                1e-3,
                n_iter=1,
                gauche=GAUCHE,
                droit=DROIT,
                sigma=SIGMA,
                dtype="float32",
            )


# ── Rectangular frames ──────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "shape", [(64, 96), (96, 64)], ids=["wide_64x96", "tall_96x64"]
)
class TestRectangular:
    """Both backends accept and converge on (Ny, Nx) with Ny != Nx.

    The position domain is anchored at ``gauche`` on both axes; the column
    axis spans ``[gauche, droit]``, the row axis spans
    ``[gauche, gauche + (droit-gauche)*Ny/Nx]`` so the pixel pitch stays
    isotropic.  We place the ground-truth spike at the centre of that domain.
    """

    def test_single_spike_recovered(self, backend, shape):
        mod, dtype = backend
        Ny, Nx = shape
        # Centre of the (anisotropic) position domain.
        range_x = DROIT - GAUCHE
        range_y = range_x * Ny / Nx
        gt = [[GAUCHE + 0.5 * range_y, GAUCHE + 0.5 * range_x]]
        acquis = make_synth_frame(gt, [1.0], N=Nx, Ny=Ny, dtype=dtype)
        assert acquis.shape == (Ny, Nx)
        res = mod.run_sfw(
            acquis, REGUL, n_iter=8, gauche=GAUCHE, droit=DROIT, sigma=SIGMA
        )
        assert res.n_spikes >= 1
        x_arr = np.array(res.x).reshape(-1, 2)
        assert closest_dist(x_arr, gt[0]) < 3.0 * range_x / Nx, (
            f"rectangular GT spike {gt[0]} not recovered "
            f"(got {x_arr.tolist()}, frame {shape})"
        )

    def test_amplitude_fit_uses_the_row_psf_width(self, backend, shape):
        """Fitting the true position of a noiseless frame must give amplitude 1.
        A PSF whose row width is scaled by the wrong axis range would not."""
        mod, dtype = backend
        Ny, Nx = shape
        range_x = DROIT - GAUCHE
        gt = [[GAUCHE + 0.5 * range_x * Ny / Nx, GAUCHE + 0.5 * range_x]]
        acquis = make_synth_frame(gt, [1.0], N=Nx, Ny=Ny, dtype=dtype)
        a, _ = mod.optimize_amplitudes(
            acquis,
            np.asarray(gt, dtype=dtype),
            1e-6,
            gauche=GAUCHE,
            droit=DROIT,
            sigma=SIGMA,
            dtype="float32" if dtype == np.float32 else "float64",
        )
        # Residual L1 shrinkage is regul / ||basis||^2 ~ 3e-4.
        assert float(np.asarray(a)[0]) == pytest.approx(1.0, abs=2e-3)

    def test_batch_accepts_rectangular(self, backend, shape):
        """The batch driver mirrors the single-frame validation."""
        Ny, Nx = shape
        # SFWResult is module-local, so the batch call must use the same
        # extension module as the matching single-frame test.
        mod, _ = backend
        range_x = DROIT - GAUCHE
        range_y = range_x * Ny / Nx
        gt = [[GAUCHE + 0.5 * range_y, GAUCHE + 0.5 * range_x]]
        frame = make_synth_frame(gt, [1.0], N=Nx, Ny=Ny, dtype=np.float64)
        batch = np.stack([frame, frame], axis=0)
        reguls = np.array([REGUL, REGUL], dtype=np.float64)
        results = mod.run_sfw_batch(batch, reguls, 8, GAUCHE, DROIT, SIGMA)
        assert len(results) == 2
        for r in results:
            assert r.n_spikes >= 1
            x_arr = np.asarray(r.x).reshape(-1, 2)
            assert closest_dist(x_arr, gt[0]) < 3.0 * range_x / Nx


# ── Standalone amplitude optimiser (SFW convex step) ─────────────────────────


def _objective(a, x, acquis, regul):
    """L(a) = ½‖Φ(a,x) − acquis‖² + regul·‖a‖₁ via the numpy forward model."""
    from sfw.astro import gaussian_forward

    a = np.asarray(a, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64).reshape(-1, 2)
    Ny, Nx = acquis.shape
    fwd = gaussian_forward(
        a, x, Ny, Nx, grid=Grid.from_bounds(GAUCHE, DROIT, Nx), sigma=SIGMA
    )
    resid = fwd - acquis.astype(np.float64)
    return 0.5 * float(np.sum(resid**2)) + regul * float(np.sum(np.abs(a)))


class TestOptimizeAmplitudes:
    def test_recovers_ground_truth_amplitudes(self, backend, two_spikes):
        mod, dtype = backend
        pos, amp = two_spikes
        acquis = make_synth_frame(pos, amp, dtype=dtype)
        dtype_str = "float32" if dtype == np.float32 else "float64"
        x = np.asarray(pos, dtype=dtype)
        a, loss = mod.optimize_amplitudes(
            acquis,
            x,
            1e-6,
            gauche=GAUCHE,
            droit=DROIT,
            sigma=SIGMA,
            dtype=dtype_str,
        )
        a = np.asarray(a)
        assert a.shape == (len(amp),)
        # Small L1 shrinkage biases amplitudes slightly low; allow a loose tol.
        assert np.allclose(a, amp, atol=5e-3), f"got {a.tolist()}, want {amp}"
        assert np.isfinite(loss)

    def test_fortran_order_inputs_match_c_order(self, backend, two_spikes):
        """Raw-pointer Eigen maps must not reinterpret NumPy's strides."""
        mod, dtype = backend
        pos, amp = two_spikes
        acquis = make_synth_frame(pos, amp, dtype=dtype)
        x = np.asarray(pos, dtype=dtype)
        dtype_str = "float32" if dtype == np.float32 else "float64"
        kwargs = {
            "gauche": GAUCHE,
            "droit": DROIT,
            "sigma": SIGMA,
            "dtype": dtype_str,
        }

        a_c, loss_c = mod.optimize_amplitudes(acquis, x, 1e-6, **kwargs)
        a_f, loss_f = mod.optimize_amplitudes(
            np.asfortranarray(acquis), np.asfortranarray(x), 1e-6, **kwargs
        )

        assert np.allclose(a_f, a_c, atol=5e-5, rtol=5e-5)
        assert loss_f == pytest.approx(loss_c, abs=5e-5, rel=5e-5)

    def test_loss_not_above_initial(self, backend, two_spikes):
        """The convex step must not increase the objective vs the a0 start."""
        mod, dtype = backend
        pos, amp = two_spikes
        acquis = make_synth_frame(pos, amp, dtype=dtype)
        dtype_str = "float32" if dtype == np.float32 else "float64"
        x = np.asarray(pos, dtype=dtype)
        a0 = np.ones(len(pos), dtype=dtype)
        regul = 5e-4
        init_loss = _objective(a0, x, acquis, regul)
        a, loss = mod.optimize_amplitudes(
            acquis,
            x,
            regul,
            a0=a0,
            gauche=GAUCHE,
            droit=DROIT,
            sigma=SIGMA,
            dtype=dtype_str,
        )
        assert loss <= init_loss + 1e-4
        # Reported loss agrees with the numpy objective at the returned a.
        assert abs(loss - _objective(a, x, acquis, regul)) < 1e-4 * (
            abs(init_loss) + 1.0
        )

    def test_nonneg_solves_constrained_problem(self, backend):
        """Reconstructing a single Gaussian from two off-centre positions on the
        same side forces one amplitude negative (extrapolation). `nonneg=True`
        drops it and refits the survivor, so the result is the minimiser over
        {a >= 0} — strictly better than clamping the free solution."""
        mod, dtype = backend
        acquis = make_synth_frame([[0.40, 0.60]], [2.0], dtype=dtype)
        dtype_str = "float32" if dtype == np.float32 else "float64"
        x = np.asarray([[0.40, 0.62], [0.40, 0.66]], dtype=dtype)
        # regul=0 -> pure least squares, so the split is unpenalised.
        a_free, _ = mod.optimize_amplitudes(
            acquis,
            x,
            0.0,
            gauche=GAUCHE,
            droit=DROIT,
            sigma=SIGMA,
            dtype=dtype_str,
        )
        a_nn, loss_nn = mod.optimize_amplitudes(
            acquis,
            x,
            0.0,
            gauche=GAUCHE,
            droit=DROIT,
            sigma=SIGMA,
            dtype=dtype_str,
            nonneg=True,
        )
        a_free = np.asarray(a_free)
        a_nn = np.asarray(a_nn)
        assert (a_free < 0).any(), f"expected a negative amplitude, got {a_free}"
        assert (a_nn >= 0).all()
        # Same support as the naive clamp, but refit — hence a lower objective.
        assert ((a_nn > 0) == (a_free > 0)).all()
        assert loss_nn < _objective(np.maximum(a_free, 0.0), x, acquis, 0.0)

    def test_ceres_float32_raises(self):
        ceres = _import_backend("sfw._cpp_sfw_ceres")
        y = np.zeros((N_ECH, N_ECH), dtype=np.float64)
        x = np.array([[0.4, 0.6]], dtype=np.float64)
        with pytest.raises(ValueError):
            ceres.optimize_amplitudes(
                y,
                x,
                1e-3,
                gauche=GAUCHE,
                droit=DROIT,
                sigma=SIGMA,
                dtype="float32",
            )


# ── grid edges ───────────────────────────────────────────────────────────────


class TestGridEdges:
    """Sources at and just past the frame edge.

    The convolution is linear: a circular one wrapped the PSF tail across the
    frame and pinned a source at column 62.5 (or 63) of 64 to column 62.0.
    Atoms may sit up to 2 sigma (3 px here) outside the frame, to explain the
    light a just-outside source spills into it.

    The model is smooth in position, so a spot cut by the edge is localised
    as precisely as one inside the frame. (A bilinear model stopped such a
    spot on a pixel centre, up to ~0.4 px off, and kept a source just outside
    on the last column.)
    """

    SIGMA_PX = 1.5
    MARGIN_PX = 3

    def _solve(self, mod, dtype, row_px, col_px):
        n = N_ECH
        yy, xx = np.mgrid[:n, :n]
        img = np.exp(
            -((yy - row_px) ** 2 + (xx - col_px) ** 2) / (2 * self.SIGMA_PX**2)
        ).astype(dtype)
        sigma = self.SIGMA_PX / n
        r = mod.run_sfw(img, 1e-4, 10, GAUCHE, DROIT, sigma, lbfgs_maxiter=200)
        x = np.asarray(r.x, dtype=np.float64).reshape(-1, 2)
        return img, sigma, np.asarray(r.a), x * (n - 1)

    @pytest.mark.parametrize(
        ("row_px", "col_px"),
        [(31.3, 62.5), (31.3, 63.0), (31.3, 0.5), (0.25, 20.3), (62.7, 63.0)],
        ids=["right", "last_column", "left", "top", "corner"],
    )
    def test_source_at_the_edge_is_not_pulled_inward(self, backend, row_px, col_px):
        mod, dtype = backend
        _, _, a, px = self._solve(mod, dtype, row_px, col_px)
        k = int(np.argmax(a))
        # 0.5-1 px with a circular convolution, up to 0.4 px with a bilinear
        # model; what remains comes from the 4-sigma cut-off of the PSF.
        np.testing.assert_allclose(px[k], [row_px, col_px], atol=0.03)

    @pytest.mark.parametrize("col_px", [64.0, 64.5])
    def test_source_just_outside_is_found_outside(self, backend, col_px):
        mod, dtype = backend
        img, sigma, a, px = self._solve(mod, dtype, 30.0, col_px)
        assert np.all(px >= -self.MARGIN_PX - 1e-6)
        assert np.all(px <= N_ECH - 1 + self.MARGIN_PX + 1e-6)
        k = int(np.argmax(a))
        assert px[k, 1] > N_ECH - 1  # not clamped onto the last column
        assert abs(px[k, 1] - col_px) < 0.25
        # The result round-trips through the amplitude refit.
        mod.optimize_amplitudes(
            img,
            (px / (N_ECH - 1)).astype(dtype),
            1e-3,
            gauche=GAUCHE,
            droit=DROIT,
            sigma=sigma,
        )

    def test_atoms_stay_within_the_margin(self, backend):
        """A bright source far outside the frame cannot drag an atom past it."""
        mod, dtype = backend
        _, _, _, px = self._solve(mod, dtype, 30.0, 70.0)
        assert np.all(px <= N_ECH - 1 + self.MARGIN_PX + 1e-6)

    def test_linear_convolution_has_no_wraparound(self, backend):
        """An atom on the last column puts no light on the first."""
        mod, _ = backend
        if not hasattr(mod, "render"):
            pytest.skip("render is cppoptlib-only")
        img = mod.render(
            np.array([1.0]),
            np.array([[0.5, 1.0]]),
            N_ECH,
            N_ECH,
            sigma=self.SIGMA_PX / N_ECH,
        )
        assert img[:, :3].max() < 1e-12 * img.max()


# ── Ceres options ────────────────────────────────────────────────────────────


@pytest.mark.parametrize("bad_memory", [0, -1])
def test_ceres_rejects_invalid_lbfgs_memory(bad_memory):
    """Invalid Ceres options used to skip the solve and return the start point."""
    ceres = _import_backend("sfw._cpp_sfw_ceres")
    img = np.zeros((N_ECH, N_ECH))
    with pytest.raises(ValueError, match="lbfgs_memory"):
        ceres.run_sfw(img, 1e-3, sigma=SIGMA, lbfgs_memory=bad_memory)
    with pytest.raises(ValueError, match="lbfgs_memory"):
        ceres.run_sfw_batch(
            img[None], np.array([1e-3]), sigma=SIGMA, lbfgs_memory=bad_memory
        )
    with pytest.raises(ValueError, match="lbfgs_memory"):
        ceres.optimize_amplitudes(
            img, np.array([[0.5, 0.5]]), 1e-3, sigma=SIGMA, lbfgs_memory=bad_memory
        )


def test_ceres_line_search_option():
    """``line_search`` picks the Wolfe interpolation; the old name is gone."""
    ceres = _import_backend("sfw._cpp_sfw_ceres")
    y = make_synth_frame(np.array([[0.5, 0.5]]), np.array([1.0]), sigma=SIGMA)
    kw = {"n_iter": 5, "gauche": GAUCHE, "droit": DROIT, "sigma": SIGMA}
    assert ceres.run_sfw(y, 1e-3, line_search="QUADRATIC", **kw).n_spikes >= 1
    with pytest.raises(TypeError, match="line_search_interpolation"):
        ceres.run_sfw(y, 1e-3, line_search_interpolation="CUBIC", **kw)
    with pytest.raises(ValueError, match="line_search"):
        ceres.run_sfw(y, 1e-3, line_search="MORE_THUENTE", **kw)


def test_backend_facts_match_solver_options():
    """The extensions state the facts SolverOptions validates against."""
    cpp = _import_backend("sfw._cpp_sfw")
    assert cpp.fixed_lbfgs_memory == 10
    assert "more_thuente" in cpp.line_searches
    assert cpp.supports_float32
