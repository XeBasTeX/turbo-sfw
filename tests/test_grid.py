"""Tests for ``sfw.Grid`` and the deprecated ``(Ny, Nx, gauche, droit, sigma)`` shim."""

import dataclasses

import numpy as np
import pytest

import sfw
from sfw import Grid


class TestGrid:
    def test_from_bounds_round_trips(self):
        g = Grid.from_bounds(0.0, 1.0, Nx=256)
        gauche, droit = g.bounds(256)
        assert gauche == pytest.approx(0.0)
        assert droit == pytest.approx(1.0)

    def test_unit_matches_historical_domain(self):
        assert Grid.unit(64).bounds(64) == pytest.approx((0.0, 1.0))

    def test_pitch_is_resolution_independent(self):
        """The point of storing pitch: one Grid, many frame widths, fixed pixel size."""
        g = Grid(origin=0.0, pitch=100.0)  # 100 nm pixels
        assert g.bounds(65)[1] == pytest.approx(6400.0)
        assert g.bounds(129)[1] == pytest.approx(12800.0)

    def test_row_bound_is_derived_not_droit(self):
        """The backend derives the row extent as range_x*Ny/Nx, not range_x."""
        g = Grid.unit(64)
        assert g.row_bound(Ny=32, Nx=64) == pytest.approx(0.5)
        assert g.row_bound(Ny=64, Nx=64) == pytest.approx(1.0)

    def test_as_kwargs_feeds_the_extension(self):
        g = Grid.unit(64)
        assert g.as_kwargs(64) == pytest.approx({"gauche": 0.0, "droit": 1.0})

    def test_sigma_from_px_matches_backend_convention(self):
        """sigma uses range_x/Nx (build_psf), NOT the position pitch range_x/(Nx-1)."""
        g = Grid.unit(128)
        assert g.sigma_from_px(1.6, Nx=128) == pytest.approx(1.6 / 128)
        assert g.sigma_from_px(1.6, Nx=128) != pytest.approx(1.6 * g.pitch)

    def test_rejects_bad_geometry(self):
        with pytest.raises(ValueError, match="pitch"):
            Grid(origin=0.0, pitch=0.0)
        with pytest.raises(ValueError, match="droit"):
            Grid.from_bounds(1.0, 0.0, Nx=64)
        with pytest.raises(ValueError, match="Nx"):
            Grid.from_bounds(0.0, 1.0, Nx=1)

    def test_frozen(self):
        # Dynamic setattr avoids a static assignment error while pinning the
        # runtime frozen-dataclass guarantee.
        attr = "origin"
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(Grid.unit(64), attr, 1.0)


def _frame(Ny=32, Nx=32):
    yy, xx = np.mgrid[0:Ny, 0:Nx]
    return np.exp(-((yy - 16) ** 2 + (xx - 12) ** 2) / (2 * 1.5**2))


class TestLegacyShim:
    def test_legacy_positional_still_works_and_warns(self):
        acquis = _frame()
        with pytest.warns(DeprecationWarning, match="deprecated"):
            run = sfw.create_runner(32, 32, 0.0, 1.0, 0.05, max_spikes=5)
        assert run(acquis, 1e-3).n_spikes > 0

    def test_legacy_keyword_still_works_and_warns(self):
        with pytest.warns(DeprecationWarning):
            sfw.create_runner(Ny=32, Nx=32, gauche=0.0, droit=1.0, sigma=0.05)

    def test_grid_form_does_not_warn(self):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            sfw.create_runner(Grid.unit(32), 0.05)
            sfw.create_runner(grid=Grid.unit(32), sigma=0.05)
            sfw.create_amplitude_optimizer(Grid.unit(32), 0.05)

    def test_legacy_and_grid_agree(self):
        """The shim must reproduce the old domain exactly."""
        acquis = _frame()
        with pytest.warns(DeprecationWarning):
            old = sfw.create_runner(32, 32, 0.0, 1.0, 0.05, max_spikes=8)
        new = sfw.create_runner(Grid.unit(32), 0.05, max_spikes=8)
        r_old, r_new = old(acquis, 1e-3), new(acquis, 1e-3)
        assert r_old.n_spikes == r_new.n_spikes
        assert np.allclose(np.asarray(r_old.x), np.asarray(r_new.x))

    def test_amplitude_optimizer_legacy_and_grid_agree(self):
        acquis = _frame()
        x = np.array([[16.0 / 31, 12.0 / 31]])
        with pytest.warns(DeprecationWarning):
            old = sfw.create_amplitude_optimizer(32, 32, 0.0, 1.0, 0.05)
        new = sfw.create_amplitude_optimizer(Grid.unit(32), 0.05)
        assert np.allclose(old(acquis, x, 1e-4)[0], new(acquis, x, 1e-4)[0])

    def test_rejects_non_grid_first_arg(self):
        with pytest.raises(TypeError, match="expects a Grid"):
            sfw.create_runner(grid="nope", sigma=0.05)

    def test_rejects_missing_sigma(self):
        with pytest.raises(TypeError, match="sigma"):
            sfw.create_runner(Grid.unit(32))

    def test_rejects_too_many_positionals(self):
        with pytest.raises(TypeError, match="at most 2 positional"):
            sfw.create_runner(Grid.unit(32), 0.05, 3)

    def test_rejects_duplicate_legacy_argument(self):
        with pytest.raises(TypeError, match="multiple values"):
            sfw.create_runner(32, 32, 0.0, 1.0, 0.05, sigma=0.02)


class TestGridDrivesFrameWidth:
    def test_bounds_track_the_acquisition_width(self):
        """One runner, two frame widths: a fixed pitch keeps the pixel size honest.

        Under the old fixed-(gauche, droit) API the physical pixel size silently
        changed with the frame width; here the recovered position of the same
        pixel scales with the grid pitch instead.
        """
        run = sfw.create_runner(Grid(origin=0.0, pitch=1.0), 1.5, max_spikes=4)
        Ny = 32
        for Nx in (32, 64):
            yy, xx = np.mgrid[0:Ny, 0:Nx]
            frame = np.exp(-((yy - 16) ** 2 + (xx - 10) ** 2) / (2 * 1.5**2))
            res = run(frame, 1e-3)
            pos = np.asarray(res.x).reshape(-1, 2)
            # pitch=1 → positions are pixel indices regardless of frame width.
            assert np.min(np.abs(pos[:, 1] - 10.0)) < 1.0
            assert np.min(np.abs(pos[:, 0] - 16.0)) < 1.0


class TestScaleInvariance:
    """The SFW objective is invariant to the physical domain; the solver must be too.

    The joint L-BFGS step optimises [a, positions] as one vector. Carrying
    positions in grid units made the two blocks' magnitudes diverge with the
    domain width, which a single scalar Hessian scaling cannot serve — position
    RMSE degraded from 0.019 px to 0.72 px over a 1e5 domain sweep. Positions are
    now unit-normalised inside the step (``pack_joint_params``).
    """

    N = 64
    GT_PX = np.array([[20.0, 18.0], [28.5, 41.3], [45.2, 30.7], [12.0, 50.0]])
    AMP = np.array([1.0, 0.8, 0.9, 0.7])
    SIGMA_PX = 1.6

    @classmethod
    def _frame(cls):
        yy, xx = np.mgrid[0 : cls.N, 0 : cls.N]
        return sum(
            a * np.exp(-((yy - r) ** 2 + (xx - c) ** 2) / (2 * cls.SIGMA_PX**2))
            for (r, c), a in zip(cls.GT_PX, cls.AMP, strict=True)
        )

    @classmethod
    def _rmse_px(cls, x_grid, s):
        px = x_grid / s * (cls.N - 1)
        d = np.linalg.norm(px[:, None, :] - cls.GT_PX[None, :, :], axis=2)
        return float(np.sqrt((d.min(axis=0) ** 2).mean()))

    @pytest.mark.parametrize("backend", ["cpp", "ceres"])
    def test_recovery_is_flat_across_domain_scales(self, backend):
        mod = pytest.importorskip(
            f"sfw._cpp_sfw{'_ceres' if backend == 'ceres' else ''}"
        )
        img = self._frame()
        rmses = []
        for s in (1.0, 1e2, 1e4, 1e5):
            sigma = self.SIGMA_PX * s / self.N  # backend PSF convention: range/Nx
            r = mod.run_sfw(img, 1e-4, 60, 0.0, s, sigma)
            rmses.append(self._rmse_px(np.asarray(r.x).reshape(-1, 2), s))
        assert max(rmses) < 0.15, f"sub-pixel recovery lost at some scale: {rmses}"
        # The real invariant: the scale must not matter. Pre-fix this spread was
        # 0.019 -> 0.72 px.
        assert max(rmses) - min(rmses) < 0.02, f"scale-dependent accuracy: {rmses}"

    def test_convex_step_is_scale_invariant(self):
        """Positions fixed -> no joint step -> invariant to the domain scale.

        Not bit-exact: ``build_psf`` evaluates exp(-(tci^2+tcj^2)/2*sigma^2) with
        numerator and denominator both scaling with the domain, so the ratio is
        mathematically identical but rounds differently. Agreement is at the
        1e-9 level, i.e. PSF-construction rounding, not algorithmic drift.
        """
        mod = pytest.importorskip("sfw._cpp_sfw")
        img = self._frame()
        ref = None
        for s in (1e-2, 1.0, 1e2, 1e4):
            x = self.GT_PX / (self.N - 1) * s
            a, loss = mod.optimize_amplitudes(
                img, x, 1e-4, gauche=0.0, droit=s, sigma=self.SIGMA_PX * s / self.N
            )
            got = (np.asarray(a), loss)
            if ref is None:
                ref = got
            else:
                assert np.allclose(got[0], ref[0], rtol=1e-9, atol=0), (
                    f"amplitudes drifted at s={s}: {got[0]} vs {ref[0]}"
                )
                assert got[1] == pytest.approx(ref[1], rel=1e-9)
