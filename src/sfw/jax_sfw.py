"""
JAX implementation of Sliding Frank-Wolfe for 2D SMLM reconstruction.

Design principles
-----------------
- **Pure functions** — no side effects; all state flows through return values.
- **Closed-over domain constants** (N_ech, sigma, h_f, …) are captured at
  factory time so XLA sees them as compile-time constants.
- **`optax.lbfgs` + `lax.scan`** — pure-XLA L-BFGS compiled into a single
  kernel; no external solver needed beyond optax.

Forward operators
-----------------
Two ``phi`` factories are available and selected automatically:

``_make_phi_scatter``
    Bilinear scatter + FFT convolution.  Exact and fast on CPU.
    Requires CUDA scatter kernels (CC ≥ 7.0) — **do not use on CC 6.x GPUs**.

``_make_phi_nufft``
    Type-1 Non-Uniform FFT (einsum over exponential phases) + FFT convolution.
    No scatter; compatible with **any** CUDA compute capability including CC 6.x.
    Numerical error vs scatter: < 1e-6 (float32 precision).

``_auto_phi`` picks scatter on CPU and NUFFT on GPU.

Variants
--------
``make_sfw_dynamic``
    Python ``for`` loop.  Arrays grow by one entry per iteration; JAX traces
    each JIT'd helper once per unique spike count and caches thereafter.

``make_sfw_static``
    Fully ``@jax.jit`` via ``lax.while_loop``.  Spike buffer pre-allocated to
    ``max_spikes``; compiled exactly once.

``make_sfw_parallel``
    Device-agnostic multi-frame parallelism via ``jax.shard_map``.
    Each device receives one (Ny, Nx) frame and runs the full static SFW
    independently — no inter-device communication.
    Works transparently on CPU virtual devices and GPU devices.
    For CPU multi-device, set
    ``XLA_FLAGS="--xla_force_host_platform_device_count=N"``
    **before** importing jax.
"""

from __future__ import annotations

import time
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax import lax
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------


class SFWResult(NamedTuple):
    a: np.ndarray  # (n_spikes,)  amplitudes
    x: np.ndarray  # (n_spikes, 2) positions
    n_spikes: int
    nrj: np.ndarray  # energy per completed iteration
    max_eta: float  # final dual-certificate value (< 1 ↔ converged)
    runtime: float  # wall-clock seconds, excluding JAX compilation


# ---------------------------------------------------------------------------
# Shared helper: run L-BFGS for a fixed number of steps via lax.scan
# ---------------------------------------------------------------------------


def _run_lbfgs(
    loss_fn,
    params0: jax.Array,
    maxiter: int,
    memory_size: int = 10,
) -> jax.Array:
    """Run ``maxiter`` steps of optax L-BFGS on ``loss_fn(params) -> scalar``.

    Uses ``lax.scan`` so the whole loop compiles into a single XLA kernel.
    ``loss_fn`` must be JAX-differentiable; it is called with gradient via
    ``jax.value_and_grad``.  ``maxiter`` must be a Python int (static).
    """
    opt = optax.lbfgs(memory_size=memory_size)
    state = opt.init(params0)

    def step(carry, _):
        params, st = carry
        val, grad = jax.value_and_grad(loss_fn)(params)
        updates, new_st = opt.update(
            grad, st, params, value=val, grad=grad, value_fn=loss_fn
        )
        return (optax.apply_updates(params, updates), new_st), None

    (params_opt, _), _ = lax.scan(step, (params0, state), None, length=maxiter)
    return params_opt


# ---------------------------------------------------------------------------
# PSF builder (shared by phi factories)
# ---------------------------------------------------------------------------


def _build_psf(
    Ny: int, Nx: int, gauche: float, droit: float, sigma: float
) -> jax.Array:
    """Return ``h_f = rfft2(gaussian_psf / sum)``, the PSF in rfft2 frequency space.

    Pixel pitch is isotropic: the column (x) axis spans ``[gauche, droit]`` and
    the row (y) axis spans ``[gauche, gauche + (droit-gauche)*Ny/Nx]`` so the
    pitch ``(droit-gauche)/Nx`` matches on both axes. Square frames (Ny == Nx)
    collapse to the historical N×N PSF.
    """
    range_x = droit - gauche
    range_y = range_x * Ny / Nx
    t_y = jnp.linspace(0, 1, Ny + 1)[:-1]
    t_x = jnp.linspace(0, 1, Nx + 1)[:-1]
    tc_y = jnp.where(t_y > 0.5, t_y - 1.0, t_y) * range_y
    tc_x = jnp.where(t_x > 0.5, t_x - 1.0, t_x) * range_x
    Yc, Xc = jnp.meshgrid(tc_y, tc_x, indexing="ij")
    h = jnp.exp(-(Yc**2 + Xc**2) / (2.0 * sigma**2))
    return jnp.fft.rfft2(h / h.sum())


# ---------------------------------------------------------------------------
# phi factories
# ---------------------------------------------------------------------------


def _make_phi_scatter(
    Ny: int, Nx: int, gauche: float, droit: float, sigma: float
) -> tuple:
    """Bilinear scatter + FFT convolution.

    Positions in the rectangular position domain are mapped to pixel indices
    via bilinear interpolation using JAX scatter (``.at[].add()``).  Column 0
    of ``x`` is the row (y) coordinate, column 1 the column (x) coordinate.

    **CPU-only**: scatter CUDA kernels are compiled for CC ≥ 7.0 only.
    Raises ``CUDA_ERROR_NOT_SUPPORTED`` on Pascal (CC 6.x) and older GPUs.
    """
    h_f = _build_psf(Ny, Nx, gauche, droit, sigma)
    range_x = droit - gauche
    sc_x = (Nx - 1) / range_x
    sc_y = (Ny - 1) / (range_x * Ny / Nx)

    def phi(a: jax.Array, x: jax.Array) -> jax.Array:
        py = (x[:, 0] - gauche) * sc_y
        px = (x[:, 1] - gauche) * sc_x
        i0 = jnp.clip(py.astype(jnp.int32), 0, Ny - 2)
        j0 = jnp.clip(px.astype(jnp.int32), 0, Nx - 2)
        di = jnp.clip(py - i0, 0.0, 1.0)
        dj = jnp.clip(px - j0, 0.0, 1.0)
        w00 = a * (1 - di) * (1 - dj)
        w10 = a * di * (1 - dj)
        w01 = a * (1 - di) * dj
        w11 = a * di * dj
        flat = i0 * Nx + j0
        sp = (
            jnp.zeros(Ny * Nx)
            .at[flat]
            .add(w00)
            .at[flat + Nx]
            .add(w10)
            .at[flat + 1]
            .add(w01)
            .at[flat + Nx + 1]
            .add(w11)
        )
        return jnp.fft.irfft2(h_f * jnp.fft.rfft2(sp.reshape(Ny, Nx)), s=(Ny, Nx))

    def phi_adj(y: jax.Array) -> jax.Array:
        return jnp.fft.irfft2(h_f * jnp.fft.rfft2(y, s=(Ny, Nx)), s=(Ny, Nx))

    return phi, phi_adj


def _make_phi_nufft(
    Ny: int, Nx: int, gauche: float, droit: float, sigma: float
) -> tuple:
    """Type-1 Non-Uniform FFT + PSF convolution.

    Each spike at position x in the rectangular position domain contributes a
    complex exponential to the 2-D non-uniform DFT:

        F[m, n] = Σ_k  a_k · exp(-2πi · freq_row[m] · px_row_k)
                             · exp(-2πi · freq_col[n] · px_col_k)

    where pixel coordinates are
    ``px_row = (x[:, 0] - gauche) * (Ny-1)/range_y``,
    ``px_col = (x[:, 1] - gauche) * (Nx-1)/range_x``
    with ``range_y = range_x * Ny / Nx`` (isotropic pitch), and frequencies are
    ``fftfreq(Ny)`` / ``rfftfreq(Nx)`` in cycles/sample.  irfft2 then applies
    the PSF in frequency space.

    **GPU-compatible on any compute capability** — no scatter operations.
    Relative L2 error vs scatter phi: O(1/min(Ny, Nx)²) — ~1% at 64,
    ~0.04% at 501.  The scatter phi uses bilinear interpolation (approximate
    DFT) while this computes the exact DFT of the Dirac.
    Complexity: O(K · Ny · Nx) per call, dominated by the einsum.
    """
    h_f = _build_psf(Ny, Nx, gauche, droit, sigma)
    freq_row = jnp.fft.fftfreq(Ny)  # (Ny,)      cycles/sample
    freq_col = jnp.fft.rfftfreq(Nx)  # (Nx//2+1,) cycles/sample
    range_x = droit - gauche
    sc_x = jnp.float32((Nx - 1) / range_x)
    sc_y = jnp.float32((Ny - 1) / (range_x * Ny / Nx))

    def phi(a: jax.Array, x: jax.Array) -> jax.Array:
        # x: (K, 2); col 0 = y-position, col 1 = x-position; a: (K,) amplitudes
        x_px_row = (x[:, 0:1] - gauche) * sc_y
        x_px_col = (x[:, 1:2] - gauche) * sc_x
        phase_r = jnp.exp(-2j * jnp.pi * freq_row[None, :] * x_px_row)
        phase_c = jnp.exp(-2j * jnp.pi * freq_col[None, :] * x_px_col)
        F = jnp.einsum("k,km,kn->mn", a.astype(jnp.complex64), phase_r, phase_c)
        return jnp.fft.irfft2(h_f * F, s=(Ny, Nx))

    def phi_adj(y: jax.Array) -> jax.Array:
        return jnp.fft.irfft2(h_f * jnp.fft.rfft2(y, s=(Ny, Nx)), s=(Ny, Nx))

    return phi, phi_adj


def _gpu_supports_scatter() -> bool:
    """Return True if the default GPU has compute capability >= 7.0 (scatter-capable)."""
    try:
        cc = jax.devices("gpu")[0].compute_capability
        return cc >= (7, 0)
    except Exception:
        return False


def _auto_phi(Ny: int, Nx: int, gauche: float, droit: float, sigma: float) -> tuple:
    """Return (phi, phi_adj) for the current JAX backend.

    CPU         → scatter (exact bilinear, faster for small K).
    GPU CC≥7.0  → scatter (CUDA scatter kernels available).
    GPU CC<7.0  → NUFFT (no scatter support; CC-agnostic einsum).
    """
    if jax.default_backend() == "gpu" and not _gpu_supports_scatter():
        return _make_phi_nufft(Ny, Nx, gauche, droit, sigma)
    return _make_phi_scatter(Ny, Nx, gauche, droit, sigma)


# ---------------------------------------------------------------------------
# Shared while_loop body (used by make_sfw_static and make_sfw_parallel)
# ---------------------------------------------------------------------------


def _make_sfw_body(
    phi,
    phi_adj,
    Ny: int,
    Nx: int,
    gauche: float,
    droit: float,
    max_spikes: int,
    lbfgs_maxiter: int,
    lbfgs_memory: int,
    tol: float,
):
    """Build ``(body_fn, cond_fn, x_init)`` for ``lax.while_loop``.

    All three are closed over ``phi`` / ``phi_adj`` and the static domain
    constants; they contain no Python-level side-effects and are XLA-safe.
    """
    # Centre the initial buffer on the column-axis midpoint; row-axis centre
    # under isotropic pitch is gauche + 0.5 * range_y but we just need any
    # interior point — the per-iteration argmax overwrites it.
    x_center = jnp.float32((gauche + droit) / 2.0)
    x_init = jnp.full((max_spikes, 2), x_center)

    def _body(carry: dict) -> dict:
        a, x = carry["a"], carry["x"]
        acquis, regul = carry["acquis"], carry["regul"]
        n_active = carry["n_active"]

        # 1. Dual certificate
        fwd = phi(a, x)
        eta = phi_adj(acquis - fwd) / regul
        eta_abs = jnp.abs(eta)
        max_val = eta_abs.max()

        # 2. New Dirac candidate (dynamic write into pre-allocated buffer).
        # Under isotropic pitch (range_y = range_x * Ny/Nx), both axes use the
        # scalar pitch range_x/Nx, so dividing by Nx is correct for both.
        flat_idx = jnp.argmax(eta_abs.ravel())
        row = flat_idx // Nx
        col = flat_idx % Nx
        x_star = jnp.stack([row, col]).astype(jnp.float32) * jnp.float32(
            (droit - gauche) / Nx
        ) + jnp.float32(gauche)
        a = a.at[n_active].set(jnp.float32(1.0))
        x = x.at[n_active].set(x_star)

        # 3. Convex step — optimise amplitudes with positions fixed
        def loss_convex(a_: jax.Array) -> jax.Array:
            return 0.5 * jnp.sum((acquis - phi(a_, x)) ** 2) + regul * jnp.sum(
                jnp.abs(a_)
            )

        a = _run_lbfgs(loss_convex, a, lbfgs_maxiter, lbfgs_memory)

        # 4. Non-convex step — joint optimisation of amplitudes + positions
        def loss_joint(params: jax.Array) -> jax.Array:
            a_ = params[:max_spikes]
            x_ = params[max_spikes:].reshape(max_spikes, 2)
            return 0.5 * jnp.sum((acquis - phi(a_, x_)) ** 2) + regul * jnp.sum(
                jnp.abs(a_)
            )

        params0 = jnp.concatenate([a, x.ravel()])
        params_opt = _run_lbfgs(loss_joint, params0, lbfgs_maxiter, lbfgs_memory)
        a = params_opt[:max_spikes]
        x = params_opt[max_spikes:].reshape(max_spikes, 2)

        # 5. Prune (soft — static shape preserved)
        a = jnp.where(jnp.abs(a) > tol, a, jnp.float32(0.0))

        # 6. Energy
        fwd2 = phi(a, x)
        nrj = 0.5 * jnp.sum((acquis - fwd2) ** 2) + regul * jnp.sum(jnp.abs(a))

        return {
            "a": a,
            "x": x,
            "n_active": n_active + jnp.int32(1),
            "max_val": max_val,
            "nrj": nrj,
            "acquis": acquis,
            "regul": regul,
        }

    def _cond(carry: dict) -> jax.Array:
        return (carry["n_active"] < max_spikes) & (carry["max_val"] >= jnp.float32(1.0))

    return _body, _cond, x_init


# ---------------------------------------------------------------------------
# Dynamic variant  (Python loop, JIT per shape)
# ---------------------------------------------------------------------------


def make_sfw_dynamic(
    Ny: int,
    Nx: int,
    gauche: float,
    droit: float,
    sigma: float,
    lbfgs_maxiter: int = 20,
    lbfgs_memory: int = 10,
    tol: float = 1e-5,
    merge_dist: float | None = None,
):
    """Return a ``run(acquis, regul, nIter)`` closure compiled for this domain.

    Per-iteration behaviour mirrors the PyTorch implementation.  Arrays grow by
    one spike per SFW step; JAX re-traces the JIT'd helpers once per unique
    size and caches every subsequent call.  Total compilation cost:
    O(nIter) traces, paid on the first invocation.

    Frames are ``(Ny, Nx)``; rectangular frames are supported with isotropic
    pixel pitch (the column axis spans ``[gauche, droit]``, the row axis
    spans ``[gauche, gauche + (droit-gauche)*Ny/Nx]``).

    The forward operator ``phi`` is selected automatically:
    NUFFT on GPU (CC-agnostic), scatter on CPU.

    ``merge_dist`` (default ``sigma/2``) collapses near-duplicate atoms that
    fixed-iter L-BFGS leaves on the flat amplitude-split ridge.  Set to 0 to
    disable.  Standard off-the-grid hygiene (Pieper-Walter 2021).
    """
    if merge_dist is None:
        merge_dist = sigma / 2.0

    # ---- phi selection ------------------------------------------------------
    phi_fn, phi_adj_fn = _auto_phi(Ny, Nx, gauche, droit, sigma)

    # JIT once; re-used across all Python-loop iterations
    _phi = jax.jit(phi_fn)
    _phi_adj = jax.jit(phi_adj_fn)

    # ---- JIT'd LBFGS steps --------------------------------------------------

    @jax.jit
    def _lbfgs_convex(
        a: jax.Array, x: jax.Array, acquis: jax.Array, regul: jax.Array
    ) -> jax.Array:
        def loss(a_: jax.Array) -> jax.Array:
            return 0.5 * jnp.sum((acquis - _phi(a_, x)) ** 2) + regul * jnp.sum(
                jnp.abs(a_)
            )

        return _run_lbfgs(loss, a, lbfgs_maxiter, lbfgs_memory)

    @jax.jit
    def _lbfgs_joint(
        a: jax.Array, x: jax.Array, acquis: jax.Array, regul: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        n = a.shape[0]

        def loss(params: jax.Array) -> jax.Array:
            a_ = params[:n]
            x_ = params[n:].reshape(n, 2)
            return 0.5 * jnp.sum((acquis - _phi(a_, x_)) ** 2) + regul * jnp.sum(
                jnp.abs(a_)
            )

        params0 = jnp.concatenate([a, x.ravel()])
        params_opt = _run_lbfgs(loss, params0, lbfgs_maxiter, lbfgs_memory)
        return params_opt[:n], params_opt[n:].reshape(n, 2)

    # ---- Main SFW loop -------------------------------------------------------

    def run(
        acquis: jax.Array,
        regul: float,
        nIter: int = 5,
        printInline: bool = False,
    ) -> SFWResult:
        t0 = time.perf_counter()

        a = jnp.empty((0,), dtype=jnp.float32)
        x = jnp.empty((0, 2), dtype=jnp.float32)
        regul_f = jnp.float32(regul)

        nrj_hist: list[float] = []
        max_val = 0.0

        for k in range(nIter):
            if printInline:
                print(f"\nStep {k} | spikes={a.shape[0]}")

            # 1. Dual certificate
            fwd = _phi(a, x) if a.shape[0] > 0 else jnp.zeros((Ny, Nx))
            eta = _phi_adj(acquis - fwd) / regul_f
            eta_abs = jnp.abs(eta)
            max_val = float(jax.block_until_ready(eta_abs.max()))

            if printInline:
                print(f"  max|eta| = {max_val:.3e}")

            if max_val < 1.0:
                nrj_hist.append(
                    float(
                        0.5 * jnp.sum((acquis - fwd) ** 2)
                        + regul_f * jnp.sum(jnp.abs(a))
                    )
                )
                break

            # 2. New Dirac candidate. Isotropic pitch → same scalar divisor on
            # both axes (gauche + (i/Nx)*range_x maps row and col alike).
            flat_idx = int(eta_abs.ravel().argmax())
            row, col = flat_idx // Nx, flat_idx % Nx
            pitch = (droit - gauche) / Nx
            x_star = jnp.array(
                [[gauche + row * pitch, gauche + col * pitch]], dtype=jnp.float32
            )
            a = jnp.concatenate([a, jnp.ones(1, dtype=jnp.float32)])
            x = jnp.concatenate([x, x_star])

            # 3. Convex step (fixed positions)
            a = _lbfgs_convex(a, x, acquis, regul_f)

            # 4. Non-convex step (joint)
            a, x = _lbfgs_joint(a, x, acquis, regul_f)

            # 5. Prune
            mask = jnp.abs(a) > tol
            a = a[mask]
            x = x[mask]

            # 5b. Atom merge: fuse near-duplicates left by the flat amplitude
            # ridge.  Greedy O(K^2) in numpy; K is small per frame.
            if merge_dist > 0.0 and a.shape[0] > 1:
                a_np = np.array(a, copy=True)
                x_np = np.array(x, copy=True)
                keep = np.ones(a_np.shape[0], dtype=bool)
                for i in range(a_np.shape[0]):
                    if not keep[i]:
                        continue
                    for j in range(i + 1, a_np.shape[0]):
                        if not keep[j]:
                            continue
                        if np.linalg.norm(x_np[i] - x_np[j]) < merge_dist:
                            wi, wj = abs(float(a_np[i])), abs(float(a_np[j]))
                            wsum = wi + wj
                            if wsum > 0.0:
                                x_np[i] = (wi * x_np[i] + wj * x_np[j]) / wsum
                            a_np[i] = a_np[i] + a_np[j]
                            keep[j] = False
                if not keep.all():
                    a = jnp.asarray(a_np[keep])
                    x = jnp.asarray(x_np[keep])

            # 6. Energy
            fwd2 = _phi(a, x) if a.shape[0] > 0 else jnp.zeros((Ny, Nx))
            nrj = float(
                0.5 * jnp.sum((acquis - fwd2) ** 2) + regul_f * jnp.sum(jnp.abs(a))
            )
            nrj_hist.append(nrj)

            if printInline:
                print(f"  Nk={a.shape[0]}  energy={nrj:.3e}")

        runtime = time.perf_counter() - t0
        return SFWResult(
            a=np.array(a),
            x=np.array(x),
            n_spikes=int(a.shape[0]),
            nrj=np.array(nrj_hist),
            max_eta=max_val,
            runtime=runtime,
        )

    return run


# ---------------------------------------------------------------------------
# Static variant  (fully @jax.jit via lax.while_loop)
# ---------------------------------------------------------------------------


def make_sfw_static(
    Ny: int,
    Nx: int,
    gauche: float,
    droit: float,
    sigma: float,
    max_spikes: int,
    lbfgs_maxiter: int = 20,
    lbfgs_memory: int = 10,
    tol: float = 1e-5,
):
    """Return a fully JIT-compiled ``run(acquis, regul)`` closure.

    The entire SFW run — including every L-BFGS solve — is one XLA program
    compiled exactly once.  Shapes never change:

    - Spike buffers pre-allocated to ``(max_spikes,)`` / ``(max_spikes, 2)``.
    - Inactive entries maintain amplitude 0 (L1 regularisation keeps them there).
    - ``lax.while_loop`` provides mathematically correct early stopping on the
      dual certificate without breaking JIT compilation.

    Frames are ``(Ny, Nx)``; rectangular frames are supported under isotropic
    pixel pitch (see ``make_sfw_dynamic``).

    The forward operator is selected automatically:
    NUFFT on GPU (CC-agnostic), scatter on CPU.
    """

    phi, phi_adj = _auto_phi(Ny, Nx, gauche, droit, sigma)
    _body, _cond, x_init = _make_sfw_body(
        phi,
        phi_adj,
        Ny,
        Nx,
        gauche,
        droit,
        max_spikes,
        lbfgs_maxiter,
        lbfgs_memory,
        tol,
    )

    @jax.jit
    def _run_jit(acquis: jax.Array, regul: jax.Array) -> dict:
        init: dict = {
            "a": jnp.zeros(max_spikes, dtype=jnp.float32),
            "x": x_init,
            "n_active": jnp.int32(0),
            "max_val": jnp.float32(2.0),  # > 1.0 so loop enters on first call
            "nrj": jnp.float32(0.0),
            "acquis": acquis,
            "regul": regul,
        }
        return lax.while_loop(_cond, _body, init)

    def run(acquis: jax.Array, regul: float) -> SFWResult:
        t0 = time.perf_counter()
        carry = jax.block_until_ready(_run_jit(acquis, jnp.float32(regul)))
        runtime = time.perf_counter() - t0

        a_buf = np.array(carry["a"])
        x_buf = np.array(carry["x"])
        mask = np.abs(a_buf) > tol
        return SFWResult(
            a=a_buf[mask],
            x=x_buf[mask],
            n_spikes=int(mask.sum()),
            nrj=np.array([float(carry["nrj"])]),
            max_eta=float(carry["max_val"]),
            runtime=runtime,
        )

    return run


# ---------------------------------------------------------------------------
# Parallel variant  (shard_map, device-agnostic)
# ---------------------------------------------------------------------------


def make_sfw_parallel(
    Ny: int,
    Nx: int,
    gauche: float,
    droit: float,
    sigma: float,
    max_spikes: int,
    lbfgs_maxiter: int = 20,
    lbfgs_memory: int = 10,
    tol: float = 1e-5,
    backend: str | None = None,
):
    """Return ``(run_batch, n_devices)`` for device-parallel SFW.

    ``run_batch(frames, regul)`` processes exactly ``n_devices`` frames in
    parallel, one frame per device, using ``jax.shard_map``.  Each device
    runs the full static SFW (``lax.while_loop``) on its frame independently;
    no inter-device communication occurs.

    Parameters
    ----------
    backend : ``"cpu"`` | ``"gpu"`` | ``None``
        Which device pool to use.  ``None`` auto-selects ``jax.default_backend()``.
        For CPU multi-device parallelism, set
        ``XLA_FLAGS="--xla_force_host_platform_device_count=N"``
        **before** importing jax.

    Returns
    -------
    run_batch : callable
        ``run_batch(frames, regul) -> list[SFWResult]``
        ``frames`` must have shape ``(n_devices, Ny, Nx)``.
    n_devices : int
        Number of devices found on the selected backend.

    Notes
    -----
    ``shard_map`` shards the leading ``frames`` axis of the input across the
    device mesh.  Each device receives a ``(1, Ny, Nx)`` slice, squeezes the
    batch dimension, and returns ``(1, max_spikes)`` / ``(1, max_spikes, 2)``
    outputs that are concatenated back to ``(n_devices, …)`` by shard_map.

    On GPU backend, NUFFT phi is used automatically (CC-agnostic).
    On CPU backend, scatter phi is used.
    """
    if backend is None:
        backend = jax.default_backend()

    devices = jax.devices(backend)
    n_dev = len(devices)

    if backend == "gpu" and not _gpu_supports_scatter():
        phi, phi_adj = _make_phi_nufft(Ny, Nx, gauche, droit, sigma)
    else:
        phi, phi_adj = _make_phi_scatter(Ny, Nx, gauche, droit, sigma)

    _body, _cond, x_init = _make_sfw_body(
        phi,
        phi_adj,
        Ny,
        Nx,
        gauche,
        droit,
        max_spikes,
        lbfgs_maxiter,
        lbfgs_memory,
        tol,
    )

    def _run_one(acquis: jax.Array, regul: jax.Array) -> dict:
        """Single-frame while_loop SFW, no Python overhead."""
        init: dict = {
            "a": jnp.zeros(max_spikes, dtype=jnp.float32),
            "x": x_init,
            "n_active": jnp.int32(0),
            "max_val": jnp.float32(2.0),
            "nrj": jnp.float32(0.0),
            "acquis": acquis,
            "regul": regul,
        }
        return lax.while_loop(_cond, _body, init)

    # ── shard_map: each device receives (1, N_ech, N_ech) and runs _run_one ──
    mesh = jax.make_mesh((n_dev,), ("frames",), devices=devices)

    def _sharded_inner(
        frames_batch: jax.Array, regul_batch: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        # frames_batch: (1, Ny, Nx) — one frame per device after sharding
        # regul_batch:  (1,)        — one regul value per device
        carry = _run_one(frames_batch[0], regul_batch[0])
        return (
            carry["a"][None],  # (1, max_spikes)     float32
            carry["x"][None],  # (1, max_spikes, 2)  float32
            carry["n_active"][None],  # (1,)                int32
            carry["max_val"][None],  # (1,)                float32
        )

    # in_specs:
    #   frames → P("frames", None, None): axis 0 sharded, spatial axes replicated
    #   regul  → P("frames"): one scalar per device, sharded along frames axis
    # out_specs: leading axis on each output corresponds to the "frames" mesh axis;
    #   shard_map concatenates along it to reconstruct the global batch dimension.
    #
    # check_vma=False: optax.lbfgs uses lax.cond internally whose branches
    # accumulate mismatched "varying manual axis" annotations (one branch marks
    # intermediates as varying over 'frames', the other does not).  The
    # underlying XLA types are identical (float32 scalars/arrays); the mismatch
    # is a JAX VMA annotation artefact.  Since devices are fully independent
    # here (no collective ops whatsoever), check_vma=False is safe — bypassing
    # this annotation check cannot produce silent numerical errors.
    _sharded = jax.shard_map(
        _sharded_inner,
        mesh=mesh,
        in_specs=(P("frames", None, None), P("frames")),
        out_specs=(
            P("frames", None),  # a:        (n_dev, max_spikes)
            P("frames", None, None),  # x:        (n_dev, max_spikes, 2)
            P("frames"),  # n_active: (n_dev,)
            P("frames"),  # max_val:  (n_dev,)
        ),
        check_vma=False,
    )
    _run_batch_jit = jax.jit(_sharded)

    # Pre-built sharding objects — avoid rebuilding on every call.
    _frames_sharding = NamedSharding(mesh, P("frames", None, None))
    _regul_sharding = NamedSharding(mesh, P("frames"))

    def run_batch(
        frames: jax.Array | np.ndarray,
        regul: float | np.ndarray | jax.Array,
    ) -> list[SFWResult]:
        """Process ``n_devices`` frames in parallel.

        Parameters
        ----------
        frames : array-like, shape ``(n_devices, Ny, Nx)``
        regul  : float or array-like shape ``(n_devices,)``
            Regularisation parameter(s).  A scalar is broadcast to all frames;
            an array lets each frame have its own value (e.g. per-frame background).

        Returns
        -------
        list of ``SFWResult``, one per frame, in the same order as ``frames``.
        """
        t0 = time.perf_counter()
        # Broadcast scalar regul to per-frame vector, then shard.
        regul_arr = jnp.broadcast_to(jnp.asarray(regul, dtype=jnp.float32), (n_dev,))
        # shard_map requires inputs to carry the matching sharding;
        # device_put distributes each axis-0 slice to its device.
        frames_sharded = jax.device_put(jnp.asarray(frames), _frames_sharding)
        regul_sharded = jax.device_put(regul_arr, _regul_sharding)
        a_buf, x_buf, n_arr, eta_arr = jax.block_until_ready(
            _run_batch_jit(frames_sharded, regul_sharded)
        )
        runtime = time.perf_counter() - t0

        a_np = np.array(a_buf)  # (n_dev, max_spikes)
        x_np = np.array(x_buf)  # (n_dev, max_spikes, 2)
        eta_np = np.array(
            eta_arr
        )  # (n_dev,) — sharded array, must gather before indexing
        results: list[SFWResult] = []
        for i in range(n_dev):
            mask = np.abs(a_np[i]) > tol
            results.append(
                SFWResult(
                    a=a_np[i][mask],
                    x=x_np[i][mask],
                    n_spikes=int(mask.sum()),
                    nrj=np.array([]),
                    max_eta=float(eta_np[i]),
                    runtime=runtime / n_dev,
                )
            )
        return results

    return run_batch, n_dev
