"""Numerics behind automatic λ selection (see :mod:`sfw.regularization`).

This module never imports :mod:`sfw.solver` at run time: the solver-backed
estimators (``"ebic"``, ``"cv"``) receive a ``make_runner`` callable, so
:class:`sfw.Runner` can itself estimate λ without an import cycle.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, get_args

import numpy as np
import numpy.typing as npt
from scipy.ndimage import gaussian_filter
from scipy.optimize import brentq
from scipy.special import ndtr, ndtri

from sfw._model import GaussianModel, PsfModel, adjoint_frame, atom_margin
from sfw._validate import as_frame, require_int
from sfw.background import MIN_NOISE, BackgroundEstimate, estimate_background
from sfw.grid import Grid, resolve_grid
from sfw.psf import PSFLike, as_psf

if TYPE_CHECKING:
    from sfw.solver import Runner

LambdaMethod = Literal["auto", "certificate", "ebic", "cv"]
LAMBDA_METHODS: tuple[str, ...] = get_args(LambdaMethod)

DEFAULT_ALPHA = 0.01
DEFAULT_LAMBDA_SCALE = 3.0
"""λ as a multiple of the frame noise, for a PSF of the reference width (1.5 px),
when none is estimated; it maximised the Jaccard index on the EPFL
``MT0.N1.HD`` benchmark (σ ≈ 1.5 px). See :func:`noise_lambda` for other
widths."""
DEFAULT_N_GRID = 12

_MIN_REGUL = 1e-12
# Background spread assumed for the PSF when no PSF is given.
_DEFAULT_SIGMA_PX = 1.5

RunnerFactory = Callable[[Grid], "Runner"]
"""Builds the solver for the ``"ebic"`` / ``"cv"`` sweeps on a given grid."""


def check_lambda_args(method: str, alpha: float, n_grid: int) -> None:
    """Validate the λ-estimation settings shared by every entry point."""
    if method not in LAMBDA_METHODS:
        raise ValueError(f"method must be one of {LAMBDA_METHODS}, got {method!r}")
    if not (np.isfinite(alpha) and 0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    require_int("n_grid", n_grid, min_value=2)


def as_rng(rng: np.random.Generator | int | None) -> np.random.Generator:
    """``rng`` as a Generator; ``None`` seeds with 0 for deterministic output."""
    return np.random.default_rng(0 if rng is None else rng)


# ── Background ───────────────────────────────────────────────────────────────


def subtract_background(
    frame: npt.ArrayLike, psf: PSFLike | None, grid: Grid | None
) -> tuple[np.ndarray, BackgroundEstimate]:
    """``(frame - bg.map, bg)``, with the background scale set by the PSF width.

    Without ``psf`` the PSF width is assumed to be 1.5 px.
    """
    arr = as_frame(frame, dtype=np.float64)
    sigma_px = _DEFAULT_SIGMA_PX
    if psf is not None and arr.shape[1] >= 2:
        nx = arr.shape[1]
        sigma_px = as_psf(psf).effective_sigma_px(resolve_grid(grid, nx), nx)
    bg = estimate_background(arr, sigma_px=sigma_px)
    return arr - bg.map, bg


def psf_noise_factor(psf: PSFLike | None, grid: Grid | None, nx: int) -> float:
    """``‖h‖₂ / ‖h_ref‖₂``: how the dual noise of ``psf`` compares with that of
    a 1.5 px Gaussian, both stamps normalised to unit sum (1 without ``psf``).

    Pixel noise of standard deviation ``s`` has standard deviation ``s · ‖h‖₂``
    in the certificate ``Φ*(noise)``, and ``‖h‖₂`` falls as ``1 / σ_px``. Scaling
    λ by this factor keeps the false-alarm level of ``lambda_scale`` the same
    at every PSF width.
    """
    if psf is None:
        return 1.0
    h = as_psf(psf).model(resolve_grid(grid, nx), nx).stamp()
    ref = GaussianModel(_DEFAULT_SIGMA_PX).stamp()
    return float(np.linalg.norm(h) / np.linalg.norm(ref))


def noise_lambda(
    lambda_scale: float,
    noise_std: float,
    psf: PSFLike | None,
    grid: Grid | None,
    nx: int,
) -> float:
    """λ for ``lambda_scale``: ``lambda_scale · noise_std · psf_noise_factor``."""
    return (
        float(lambda_scale)
        * max(float(noise_std), MIN_NOISE)
        * psf_noise_factor(psf, grid, nx)
    )


# ── Linear operators matching the C++ ForwardModel ──────────────────────────


def _forward_frame(
    a: np.ndarray,
    positions: np.ndarray,
    shape: tuple[int, int],
    model: PsfModel,
    sigma_px: float,
    grid: Grid,
) -> np.ndarray:
    """Forward image ``Φ(a, positions)`` matching ``ForwardModel::phi_fwd``."""
    if a.size == 0:
        return np.zeros(shape, dtype=np.float64)
    margin = atom_margin(sigma_px, model.stamp().shape)
    return model.render(
        np.asarray(a, dtype=np.float64), grid.to_pixels(positions, shape), shape, margin
    )


# ── Dual-certificate statistics ─────────────────────────────────────────────


def _excursion_z(h: np.ndarray, shape: tuple[int, int], alpha: float) -> float:
    """Threshold ``u`` such that ``P(max Z > u) ≈ alpha`` for unit-variance
    ``Z = Φ*w / (σ_w ‖h‖₂)``."""
    ny, nx = shape
    n_px = float(ny * nx)
    h2 = float(np.sum(h * h))
    r10 = float(np.sum(h[:-1, :] * h[1:, :])) / h2 if h.shape[0] > 1 else 0.0
    r01 = float(np.sum(h[:, :-1] * h[:, 1:])) / h2 if h.shape[1] > 1 else 0.0
    lam_y = max(2.0 * (1.0 - r10), 0.0)
    lam_x = max(2.0 * (1.0 - r01), 0.0)
    det_sqrt = float(np.sqrt(lam_y * lam_x))

    u_bonf = float(ndtri(1.0 - alpha / max(n_px, 1.0)))
    perim_coeff = ((ny - 1) * np.sqrt(lam_y) + (nx - 1) * np.sqrt(lam_x)) / (
        2.0 * np.pi
    )
    area_coeff = ((ny - 1) * (nx - 1) * det_sqrt) / ((2.0 * np.pi) ** 1.5)

    def exc_prob(u: float) -> float:
        tail = float(ndtr(-u))
        e_chi = tail + (perim_coeff + area_coeff * max(u, 0.0)) * float(
            np.exp(-0.5 * u * u)
        )
        return min(e_chi, n_px * tail) - alpha

    lo = float(ndtri(1.0 - min(alpha, 0.5)))
    hi = max(u_bonf + 1.0, lo + 2.0)
    if exc_prob(lo) <= 0.0:
        return min(lo, u_bonf)
    return min(float(brentq(exc_prob, lo, hi)), u_bonf)


def _dual_noise_and_adj(
    sub: np.ndarray, noise_std: float, h: np.ndarray
) -> tuple[float, np.ndarray]:
    """Return ``(sigma_dual, adj0)`` where ``adj0 = Φ*(sub)``.

    Combines the white-noise dual std ``noise_std * ‖h‖₂`` with an empirical
    pedestal-invariant lower-tail spread ``q50 − q15.87`` under iterative
    upper-tail clipping. Because non-negative emitters only bias ``Φ*(sub)``
    upward, the clipped lower tail measures spatially correlated background
    fluctuations directly in dual space without constant-offset bias.
    """
    h_l2 = float(np.linalg.norm(h))
    sigma_white = max(float(noise_std), 0.0) * h_l2
    adj0 = adjoint_frame(sub, h)

    # On purely non-negative acquisitions (e.g. noiseless synthetic images),
    # positive PSF tails can otherwise mimic a non-zero lower-quartile spread.
    has_signed_fluctuations = bool((sub < -1e-12 * max(float(sub.max()), 1.0)).any())
    sigma_emp = 0.0
    if has_signed_fluctuations:
        vals = adj0.ravel()
        for _ in range(6):
            if vals.size < 32:
                break
            q16, q50 = np.percentile(vals, [15.8655, 50.0])
            spread = float(q50 - q16)
            if spread <= 0.0:
                sigma_emp = 0.0
                break
            sigma_emp = spread
            keep = vals <= (q50 + 2.5 * spread)
            if int(keep.sum()) == vals.size or int(keep.sum()) < 32:
                break
            vals = vals[keep]

    return max(sigma_white, sigma_emp), adj0


@dataclass(frozen=True, eq=False)
class _Dual:
    """A background-subtracted frame and its dual-space statistics."""

    sub: np.ndarray
    grid: Grid
    model: PsfModel  # NumPy forward model
    h: np.ndarray  # its stamp: the PSF at integer offsets
    sigma_px: float  # PSF width in source pixels
    sigma_dual: float  # noise std of Φ*(sub)
    adj0: np.ndarray  # Φ*(sub)

    @classmethod
    def of(cls, sub: np.ndarray, noise_std: float, psf: PSFLike, grid: Grid) -> _Dual:
        nx = sub.shape[1]
        model = as_psf(psf)
        fwd = model.model(grid, nx)
        h = fwd.stamp()
        sigma_dual, adj0 = _dual_noise_and_adj(sub, noise_std, h)
        return cls(
            sub, grid, fwd, h, model.effective_sigma_px(grid, nx), sigma_dual, adj0
        )

    @property
    def shape(self) -> tuple[int, int]:
        return self.sub.shape  # type: ignore[return-value]

    @property
    def peak(self) -> float:
        """Brightest ``Φ*`` response: the smallest λ that keeps the measure empty."""
        return float(self.adj0.max())

    def threshold(self, alpha: float) -> float:
        """λ whose certificate exceeds 1 on pure noise with probability ``alpha``."""
        return self.sigma_dual * _excursion_z(self.h, self.shape, alpha)

    def is_noiseless(self) -> bool:
        """Whether the noise is negligible next to the brightest ``Φ*`` response.

        The ratio is deliberately tiny: a high dynamic range (one very bright
        source) must not pass for a clean frame, or faint sources are lost.
        """
        return self.sigma_dual <= max(1e-6 * self.peak, MIN_NOISE)


def _noiseless_lambda(peak_adj: float) -> float:
    """Regularisation for clean noiseless frames (avoids subpixel
    discretisation ghosts)."""
    if peak_adj <= 0.0:
        return _MIN_REGUL
    return max(2e-3 * peak_adj, _MIN_REGUL)


# ── Estimators ───────────────────────────────────────────────────────────────


def _certificate_lambda(d: _Dual, alpha: float) -> float:
    if d.is_noiseless():
        return _noiseless_lambda(d.peak)
    return max(d.threshold(alpha), _MIN_REGUL)


def _path_floor(
    d: _Dual, alpha: float, min_floor_alpha: float
) -> tuple[float | None, float]:
    """``(early λ, path floor)`` for the λ-path estimators.

    The early λ is set when no path is worth solving: an empty or noiseless
    frame, or a brightest response below the noise floor of the path.
    """
    if d.peak <= 0.0:
        return _MIN_REGUL, 0.0
    if d.is_noiseless():
        return _noiseless_lambda(d.peak), 0.0
    lam_floor = d.threshold(min(max(alpha, min_floor_alpha), 0.5))
    if d.peak <= lam_floor:
        return max(d.threshold(alpha), _MIN_REGUL), lam_floor
    return None, lam_floor


def _float64_runner(runner: Runner) -> Runner:
    """The path is solved as one batch, and batches are float64 only."""
    if runner.options.dtype == "float64":
        return runner
    return runner.with_options(dtype="float64")


def _path_fits(
    runner: Runner, d: _Dual, y: np.ndarray, lams: np.ndarray, n_threads: int
) -> list[tuple[np.ndarray, np.ndarray] | None]:
    """Solve ``y`` along ``lams`` in one batch and refit each support.

    Returns, per λ, ``None`` when no atom lands in the frame, else the unbiased
    non-negative amplitudes and the forward image they predict.
    """
    runner = _float64_runner(runner)
    ny, nx = d.shape
    recs = runner.run_batch(
        np.broadcast_to(y, (len(lams), ny, nx)), lams, n_threads=n_threads
    )
    refit = runner.amplitude_optimizer(nonneg=True)
    fits: list[tuple[np.ndarray, np.ndarray] | None] = []
    for rec in recs:
        rc = rec.cropped()
        if rc.n_spikes == 0:
            fits.append(None)
            continue
        a, _ = refit(y, rc.positions, 0.0, a0=rc.a)
        fits.append(
            (a, _forward_frame(a, rc.positions, d.shape, d.model, d.sigma_px, d.grid))
        )
    return fits


def _ebic_lambda(
    d: _Dual,
    runner: Runner,
    *,
    alpha: float,
    n_grid: int,
    n_threads: int,
    gamma: float = 0.5,
) -> float:
    """Extended BIC over a λ path above the certificate noise floor."""
    early, lam_floor = _path_floor(d, alpha, 0.05)
    if early is not None:
        return early
    sub = d.sub
    n_px = sub.size
    lam_max = d.peak
    lams = np.geomspace(lam_max * 0.95, lam_floor, n_grid)
    lams_all = np.concatenate([[lam_max * 1.02], lams])

    res_imgs: list[np.ndarray] = [sub]
    k_all = np.zeros(len(lams_all), dtype=np.int32)
    for i, fit in enumerate(_path_fits(runner, d, sub, lams, n_threads), start=1):
        if fit is None:
            res_imgs.append(sub)
            continue
        a, pred = fit
        a_peak = float(a.max()) if a.size else 0.0
        k_all[i] = int(np.sum(a > 1e-3 * a_peak)) if a_peak > 0.0 else 0
        res_imgs.append(sub - pred)

    # Local variance map from the finest-lambda residual captures spatially
    # localised shot noise and PSF mismatch around bright emitters without
    # getting diluted by empty background pixels.
    r_fine = res_imgs[-1]
    h_l2 = float(np.linalg.norm(d.h))
    var_bg = max((d.sigma_dual / max(h_l2, 1e-12)) ** 2, 1e-24)
    dof_scale = float(n_px) / float(max(n_px - 3 * int(k_all[-1]), 1))
    var_local = np.maximum(
        var_bg,
        dof_scale * gaussian_filter(r_fine * r_fine, sigma=max(1.5 * d.sigma_px, 2.0)),
    )

    chi2 = np.array([float(np.sum((r * r) / var_local)) for r in res_imgs])
    penalty = (3.0 + 2.0 * gamma) * float(np.log(max(n_px, 2)))
    ebic = chi2 + penalty * k_all
    # Several λ often give the same fit; their scores then differ only by the
    # solver's convergence noise (~1e-4 here: chi2 is in units of the noise
    # variance, against a penalty of ~30 per atom). Take the smallest λ among
    # those ties (lams_all is decreasing), the most sensitive one, so the
    # choice does not depend on rounding or on the data's scale.
    chosen = int(np.flatnonzero(ebic <= float(ebic.min()) + 1e-3)[-1])
    return max(float(lams_all[chosen]), _MIN_REGUL)


def _cv_lambda(
    d: _Dual,
    runner: Runner,
    *,
    alpha: float,
    n_grid: int,
    n_threads: int,
    rng: np.random.Generator,
) -> float:
    """Data-fission cross-validation with the one-standard-error rule."""
    early, lam_floor = _path_floor(d, alpha, 0.10)
    if early is not None:
        return early
    sub = d.sub

    h_l2 = float(np.linalg.norm(d.h))
    sigma_bg_eff = d.sigma_dual / max(h_l2, 1e-12)
    lap = sub - 0.25 * (
        np.roll(sub, 1, axis=0)
        + np.roll(sub, -1, axis=0)
        + np.roll(sub, 1, axis=1)
        + np.roll(sub, -1, axis=1)
    )
    var_local = np.maximum(
        sigma_bg_eff**2, (4.0 / 5.0) * gaussian_filter(lap * lap, sigma=1.5)
    )

    z = rng.normal(0.0, np.sqrt(var_local))
    y_train = sub + z
    y_val = sub - z

    lam_max_tr = float(adjoint_frame(y_train, d.h).max())
    lam_min_tr = float(np.sqrt(2.0)) * lam_floor
    if lam_max_tr <= lam_min_tr:
        return max(lam_floor, _MIN_REGUL)
    lams_tr = np.geomspace(lam_max_tr * 0.95, lam_min_tr, n_grid)
    lams_all = np.concatenate([[lam_max_tr * 1.02], lams_tr])

    sq0 = (y_val * y_val).ravel()
    sq_list: list[np.ndarray] = [sq0]
    for fit in _path_fits(runner, d, y_train, lams_tr, n_threads):
        sq_list.append(sq0 if fit is None else ((fit[1] - y_val) ** 2).ravel())

    means = [float(np.mean(s)) for s in sq_list]
    best_idx = int(np.argmin(means))
    sq_best = sq_list[best_idx]
    chosen_idx = best_idx
    for i in range(best_idx):
        diff = sq_list[i] - sq_best
        se_diff = float(np.std(diff) / np.sqrt(diff.size))
        if float(np.mean(diff)) <= se_diff:
            chosen_idx = i
            break

    return max(float(lams_all[chosen_idx]) / float(np.sqrt(2.0)), _MIN_REGUL)


def lambda_for(
    sub: np.ndarray,
    noise_std: float,
    *,
    psf: PSFLike,
    grid: Grid,
    method: LambdaMethod,
    make_runner: RunnerFactory,
    alpha: float = DEFAULT_ALPHA,
    n_grid: int = DEFAULT_N_GRID,
    n_threads: int = 0,
    rng: np.random.Generator | int | None = None,
) -> float:
    """λ for an already background-subtracted frame with pixel noise ``noise_std``.

    ``make_runner`` is only called by the solver-backed methods.
    """
    d = _Dual.of(sub, noise_std, psf, grid)
    if method in ("auto", "certificate"):
        return _certificate_lambda(d, float(alpha))
    runner = make_runner(grid)
    if method == "ebic":
        return _ebic_lambda(
            d, runner, alpha=float(alpha), n_grid=int(n_grid), n_threads=n_threads
        )
    return _cv_lambda(
        d,
        runner,
        alpha=float(alpha),
        n_grid=int(n_grid),
        n_threads=n_threads,
        rng=as_rng(rng),
    )


def subtract_and_estimate(
    frame: npt.ArrayLike,
    psf: PSFLike,
    grid: Grid | None,
    method: LambdaMethod,
    *,
    make_runner: RunnerFactory,
    alpha: float = DEFAULT_ALPHA,
    n_grid: int = DEFAULT_N_GRID,
    n_threads: int = 0,
    rng: np.random.Generator | int | None = None,
) -> tuple[np.ndarray, float]:
    """Return ``(frame - bg.map, λ)``: the frame to solve and its λ.

    Every automatic-λ entry point goes through here, so that λ is never
    estimated on one frame and applied to another.
    """
    check_lambda_args(method, alpha, n_grid)
    sub, bg = subtract_background(frame, psf, grid)
    lam = lambda_for(
        sub,
        bg.noise_std,
        psf=psf,
        grid=resolve_grid(grid, sub.shape[1]),
        method=method,
        make_runner=make_runner,
        alpha=alpha,
        n_grid=n_grid,
        n_threads=n_threads,
        rng=rng,
    )
    return sub, lam
