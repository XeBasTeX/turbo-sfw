"""Parity + ground-truth tests for the C++ SFW backends.

Both backends (``sfw._cpp_sfw`` cppoptlib, ``sfw._cpp_sfw_ceres`` Ceres)
are parametrized through the ``backend`` fixture below. Modules not built
on this host are skipped automatically.

The two implementations differ in optimiser strategy (cppoptlib uses a
Wolfe line search, Ceres uses BISECTION + Wolfe-driven L-BFGS, JAX uses a
fixed-step L-BFGS), so we check physical correctness — positions close to
ground truth, energy non-increasing — rather than bitwise equality.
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
    """(run_sfw callable, ndarray dtype) for each available backend."""
    modname, dtype = request.param
    mod = _import_backend(modname)
    return mod.run_sfw, dtype


# ── fixtures ─────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def one_spike():
    pos, amp = [[0.40, 0.60]], [1.0]
    return pos, amp


@pytest.fixture(scope="module")
def two_spikes():
    pos, amp = [[0.25, 0.30], [0.70, 0.65]], [0.8, 1.2]
    return pos, amp


def _run_jax(acquis, regul, nIter):
    from sfw.jax_sfw import make_sfw_dynamic
    import jax.numpy as jnp

    run = make_sfw_dynamic(acquis.shape[0], acquis.shape[1], GAUCHE, DROIT, SIGMA)
    return run(jnp.asarray(acquis, dtype=jnp.float32), regul, nIter)


# ── tests ────────────────────────────────────────────────────────────────────


class TestFFTRoundTrip:
    def test_zero_iter_energy_matches_residual(self, backend):
        """At nIter=1 with a large regul, no spike is added and energy = ½‖y‖²."""
        run_sfw, dtype = backend
        rng = np.random.default_rng(0)
        y = rng.standard_normal((N_ECH, N_ECH)).astype(dtype)
        res = run_sfw(y, 100.0, nIter=1, gauche=GAUCHE, droit=DROIT, sigma=SIGMA)
        assert res.n_spikes == 0
        expected = 0.5 * float(np.sum(y.astype(np.float64) ** 2))
        assert abs(res.energy[0] - expected) / (expected + 1e-8) < 1e-4


class TestOneSpike:
    def test_finds_spike(self, backend, one_spike):
        run_sfw, dtype = backend
        pos, amp = one_spike
        acquis = make_synth_frame(pos, amp, dtype=dtype)
        res = run_sfw(acquis, REGUL, nIter=8, gauche=GAUCHE, droit=DROIT, sigma=SIGMA)
        assert res.n_spikes >= 1
        assert closest_dist(np.array(res.x).reshape(-1, 2), pos[0]) < TOL_POS

    def test_matches_jax_position(self, backend, one_spike):
        run_sfw, dtype = backend
        pos, amp = one_spike
        acquis = make_synth_frame(pos, amp, dtype=dtype)
        jax_res = _run_jax(acquis, REGUL, nIter=8)
        cpp_res = run_sfw(
            acquis, REGUL, nIter=8, gauche=GAUCHE, droit=DROIT, sigma=SIGMA
        )

        assert jax_res.n_spikes >= 1 and cpp_res.n_spikes >= 1
        cx = np.array(cpp_res.x).reshape(-1, 2)
        for j_pos in jax_res.x.reshape(-1, 2):
            nearest = np.linalg.norm(cx - j_pos, axis=1).min()
            assert nearest < TOL_POS, (
                f"JAX spike {j_pos} has no C++ counterpart within {TOL_POS:.4f}"
            )

    def test_energy_non_increasing(self, backend, one_spike):
        run_sfw, dtype = backend
        pos, amp = one_spike
        acquis = make_synth_frame(pos, amp, dtype=dtype)
        res = run_sfw(acquis, 0.05, nIter=8, gauche=GAUCHE, droit=DROIT, sigma=SIGMA)
        nrj = res.energy
        assert len(nrj) >= 1
        for i in range(1, len(nrj)):
            assert nrj[i] <= nrj[i - 1] + 1e-3, (
                f"Energy increased: {nrj[i - 1]:.4e} -> {nrj[i]:.4e}"
            )

    def test_energy_close_to_jax(self, backend, one_spike):
        run_sfw, dtype = backend
        pos, amp = one_spike
        acquis = make_synth_frame(pos, amp, dtype=dtype)
        jax_res = _run_jax(acquis, REGUL, nIter=8)
        cpp_res = run_sfw(
            acquis, REGUL, nIter=8, gauche=GAUCHE, droit=DROIT, sigma=SIGMA
        )

        jnrj = float(jax_res.nrj[-1]) if len(jax_res.nrj) > 0 else float("nan")
        cnrj = cpp_res.energy[-1] if len(cpp_res.energy) > 0 else float("nan")
        relerr = abs(cnrj - jnrj) / (abs(jnrj) + 1e-8)
        # Ceres BISECTION + Wolfe may converge a little deeper than JAX's
        # fixed-step L-BFGS; 20% slack covers both backends.
        assert relerr < 0.20, (
            f"Energy relative diff {relerr:.3f}: C++={cnrj:.4e}, JAX={jnrj:.4e}"
        )


class TestTwoSpikes:
    def test_finds_both(self, backend, two_spikes):
        run_sfw, dtype = backend
        pos, amp = two_spikes
        acquis = make_synth_frame(pos, amp, dtype=dtype)
        res = run_sfw(acquis, REGUL, nIter=10, gauche=GAUCHE, droit=DROIT, sigma=SIGMA)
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
        run_sfw, dtype = backend
        Ny, Nx = shape
        # Centre of the (anisotropic) position domain.
        range_x = DROIT - GAUCHE
        range_y = range_x * Ny / Nx
        gt = [[GAUCHE + 0.5 * range_y, GAUCHE + 0.5 * range_x]]
        acquis = make_synth_frame(gt, [1.0], N=Nx, Ny=Ny, dtype=dtype)
        assert acquis.shape == (Ny, Nx)
        res = run_sfw(acquis, REGUL, nIter=8, gauche=GAUCHE, droit=DROIT, sigma=SIGMA)
        assert res.n_spikes >= 1
        x_arr = np.array(res.x).reshape(-1, 2)
        assert closest_dist(x_arr, gt[0]) < 3.0 * range_x / Nx, (
            f"rectangular GT spike {gt[0]} not recovered "
            f"(got {x_arr.tolist()}, frame {shape})"
        )

    def test_batch_accepts_rectangular(self, backend, shape):
        """The batch driver mirrors the single-frame validation."""
        Ny, Nx = shape
        # Resolve which extension module owns this run_sfw — the SFWResult
        # type is module_local, so render_splat_batch / run_sfw_batch must be
        # called on the same module.
        mod = None
        for candidate in ("sfw._cpp_sfw", "sfw._cpp_sfw_ceres"):
            try:
                m = importlib.import_module(candidate)
            except ImportError:
                continue
            if m.run_sfw is backend[0]:
                mod = m
                break
        assert mod is not None, "could not resolve backend module"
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


class TestJaxRectangular:
    """JAX dynamic backend on rectangular frames."""

    @pytest.mark.parametrize(
        "shape", [(64, 96), (96, 64)], ids=["wide_64x96", "tall_96x64"]
    )
    def test_single_spike_recovered(self, shape):
        Ny, Nx = shape
        range_x = DROIT - GAUCHE
        range_y = range_x * Ny / Nx
        gt = [[GAUCHE + 0.5 * range_y, GAUCHE + 0.5 * range_x]]
        acquis = make_synth_frame(gt, [1.0], N=Nx, Ny=Ny, dtype=np.float32)
        res = _run_jax(acquis, REGUL, nIter=8)
        assert res.n_spikes >= 1
        x_arr = np.array(res.x).reshape(-1, 2)
        assert closest_dist(x_arr, gt[0]) < 3.0 * range_x / Nx
