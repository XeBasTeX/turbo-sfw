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

REGUL = 5e-4


# ── backend matrix ───────────────────────────────────────────────────────────


def _import_backend(modname: str):
    try:
        return importlib.import_module(modname)
    except ImportError:
        pytest.skip(f"{modname} extension not built")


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


@pytest.fixture(
    params=[
        pytest.param(("sfw._cpp_sfw", np.float32), id="cppoptlib"),
        pytest.param(("sfw._cpp_sfw_ceres", np.float64), id="ceres"),
    ]
)
def amp_backend(request):
    """(module, ndarray dtype) for the standalone amplitude optimiser."""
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
    def test_zero_iter_energy_matches_residual(self, backend):
        """At nIter=1 with a large regul, no spike is added and energy = ½‖y‖²."""
        mod, dtype = backend
        rng = np.random.default_rng(0)
        y = rng.standard_normal((N_ECH, N_ECH)).astype(dtype)
        res = mod.run_sfw(y, 100.0, nIter=1, gauche=GAUCHE, droit=DROIT, sigma=SIGMA)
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
    def test_recovers_ground_truth_position(self, backend, one_spike):
        mod, dtype = backend
        pos, amp = one_spike
        acquis = make_synth_frame(pos, amp, dtype=dtype)
        result = mod.run_sfw(
            acquis, REGUL, nIter=8, gauche=GAUCHE, droit=DROIT, sigma=SIGMA
        )
        assert result.n_spikes >= 1
        cx = np.array(result.x).reshape(-1, 2)
        assert closest_dist(cx, pos[0]) < TOL_POS, (
            f"GT spike {pos[0]} has no recovered counterpart within {TOL_POS:.4f}"
        )

    def test_energy_non_increasing(self, backend, one_spike):
        mod, dtype = backend
        pos, amp = one_spike
        acquis = make_synth_frame(pos, amp, dtype=dtype)
        res = mod.run_sfw(
            acquis, 0.05, nIter=8, gauche=GAUCHE, droit=DROIT, sigma=SIGMA
        )
        nrj = res.energy
        assert len(nrj) >= 1
        for i in range(1, len(nrj)):
            assert nrj[i] <= nrj[i - 1] + 1e-3, (
                f"Energy increased: {nrj[i - 1]:.4e} -> {nrj[i]:.4e}"
            )


class TestTwoSpikes:
    def test_finds_both(self, backend, two_spikes):
        mod, dtype = backend
        pos, amp = two_spikes
        acquis = make_synth_frame(pos, amp, dtype=dtype)
        res = mod.run_sfw(
            acquis, REGUL, nIter=10, gauche=GAUCHE, droit=DROIT, sigma=SIGMA
        )
        assert res.n_spikes >= 2
        x_arr = np.array(res.x).reshape(-1, 2)
        for gtp in pos:
            assert closest_dist(x_arr, gtp) < TOL_POS, (
                f"GT spike {gtp} not recovered within {TOL_POS:.4f}"
            )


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
                nIter=1,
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
            acquis, REGUL, nIter=8, gauche=GAUCHE, droit=DROIT, sigma=SIGMA
        )
        assert res.n_spikes >= 1
        x_arr = np.array(res.x).reshape(-1, 2)
        assert closest_dist(x_arr, gt[0]) < 3.0 * range_x / Nx, (
            f"rectangular GT spike {gt[0]} not recovered "
            f"(got {x_arr.tolist()}, frame {shape})"
        )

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


# ── Standalone amplitude optimiser (SFW convex step) ─────────────────────────


def _objective(a, x, acquis, regul):
    """L(a) = ½‖Φ(a,x) − acquis‖² + regul·‖a‖₁ via the numpy forward model."""
    from sfw.astro import gaussian_forward

    a = np.asarray(a, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64).reshape(-1, 2)
    Ny, Nx = acquis.shape
    fwd = gaussian_forward(a, x, Ny, Nx, gauche=GAUCHE, droit=DROIT, sigma=SIGMA)
    resid = fwd - acquis.astype(np.float64)
    return 0.5 * float(np.sum(resid**2)) + regul * float(np.sum(np.abs(a)))


class TestOptimizeAmplitudes:
    def test_recovers_ground_truth_amplitudes(self, amp_backend, two_spikes):
        mod, dtype = amp_backend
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

    def test_fortran_order_inputs_match_c_order(self, amp_backend, two_spikes):
        """Raw-pointer Eigen maps must not reinterpret NumPy's strides."""
        mod, dtype = amp_backend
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

    def test_loss_not_above_initial(self, amp_backend, two_spikes):
        """The convex step must not increase the objective vs the a0 start."""
        mod, dtype = amp_backend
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

    def test_nonneg_solves_constrained_problem(self, amp_backend):
        """Reconstructing a single Gaussian from two off-centre positions on the
        same side forces one amplitude negative (extrapolation). `nonneg=True`
        drops it and refits the survivor, so the result is the minimiser over
        {a >= 0} — strictly better than clamping the free solution."""
        mod, dtype = amp_backend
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
