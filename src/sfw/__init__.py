"""
sfw — Sliding Frank-Wolfe for 2D SMLM reconstruction.

Backends
--------
The **C++ backends** (``_cpp_sfw`` cppoptlib / ``_cpp_sfw_ceres`` Ceres) are the
solver. Use ``create_runner`` to get a per-frame callable::

    run = sfw.create_runner(Ny, Nx, gauche, droit, sigma, backend='cpp')
    result = run(acquis, regul)   # SFWResult(a, x, n_spikes, energy, max_eta, runtime)

    run = sfw.create_runner(Ny, Nx, gauche, droit, sigma, backend='ceres')

To optimise amplitudes for a fixed set of positions (the SFW convex step)::

    opt = sfw.create_amplitude_optimizer(Ny, Nx, gauche, droit, sigma)
    a, loss = opt(acquis, x, regul)   # x is (K, 2); a is (K,)

Rectangular frames (``Ny != Nx``) are supported. Pass ``Ny == Nx`` for square.

Install matrix
--------------
- ``pip install og-smlm``           → C++ backends (cpp + ceres)
- ``pip install og-smlm[napari]``   → + napari plugin
- ``pip install og-smlm[astro]``    → + JWST/astronomy helpers (sfw.astro)
- ``pip install og-smlm[all]``      → everything

Utilities (always available):
    BackgroundEstimate, estimate_background
    estimate_psf_sigma, check_sigma
    render  (matplotlib-based rendering of measures)
    astro   (JWST/astronomy FITS + PSF helpers; stpsf via the `astro` extra)
"""

from __future__ import annotations

import importlib.util

from sfw import astro, render
from sfw.background import BackgroundEstimate, estimate_background
from sfw.psf import check_sigma, estimate_psf_sigma

# The C++ extensions are imported lazily inside create_runner to keep
# `import sfw` cheap and to avoid loading libomp eagerly: Ceres pulls in a
# second libomp (via libopenblas/libcholmod) which cannot coexist with the
# one already loaded on macOS without KMP_DUPLICATE_LIB_OK=TRUE; deferring the
# import means users of just the cpp backend never trigger the clash.
_CPP_AVAILABLE = importlib.util.find_spec("sfw._cpp_sfw") is not None
_CERES_AVAILABLE = importlib.util.find_spec("sfw._cpp_sfw_ceres") is not None


def create_runner(
    Ny: int,
    Nx: int,
    gauche: float,
    droit: float,
    sigma: float,
    backend: str = "cpp",
    psf=None,
    **kwargs,
):
    """Return a per-frame SFW callable for the chosen backend.

    Parameters
    ----------
    Ny, Nx, gauche, droit, sigma : domain parameters.  Pass ``Ny == Nx`` for
        square frames; rectangular (``Ny != Nx``) frames are supported.
    backend : ``'cpp'`` (default, cppoptlib) or ``'ceres'``
    psf : optional ``(kh, kw)`` PSF stamp (numpy array). When given, the forward
        model convolves with this kernel instead of the analytic Gaussian, and
        ``sigma`` only sets the ``merge_dist`` default. The stamp's pixel scale
        must match the acquisition.
    **kwargs :
        forwarded to ``run_sfw`` (e.g. ``max_spikes``).

    Returns
    -------
    run : callable
        ``run(acquis, regul) -> SFWResult``
    """
    if backend not in ("cpp", "ceres"):
        raise ValueError(f"backend must be 'cpp' or 'ceres', got {backend!r}")

    if backend == "ceres":
        if not _CERES_AVAILABLE:
            raise ImportError(
                "Ceres backend extension `_cpp_sfw_ceres` is not available — "
                "macOS wheels include it; on Linux build from source with "
                "`apt install libceres-dev` then `pip install --no-binary og-smlm og-smlm`."
            )
        from sfw import _cpp_sfw_ceres as _ext
    else:
        if not _CPP_AVAILABLE:
            raise ImportError(
                "C++ backend extension `_cpp_sfw` is not available — "
                "reinstall the wheel via `pip install --force-reinstall og-smlm`."
            )
        from sfw import _cpp_sfw as _ext

    max_spikes = kwargs.pop("max_spikes", 160)
    cpp_kwargs = dict(kwargs)
    cpp_kwargs.setdefault("gauche", gauche)
    cpp_kwargs.setdefault("droit", droit)
    cpp_kwargs.setdefault("sigma", sigma)
    if psf is not None:
        import numpy as _np

        cpp_kwargs["psf"] = _np.ascontiguousarray(psf, dtype=_np.float64)

    def _run(acquis, regul):
        return _ext.run_sfw(acquis, regul, max_spikes, **cpp_kwargs)

    return _run


def create_amplitude_optimizer(
    Ny: int,
    Nx: int,
    gauche: float,
    droit: float,
    sigma: float,
    backend: str = "cpp",
    psf=None,
    **kwargs,
):
    """Return a callable that optimises amplitudes for fixed positions.

    This exposes the SFW convex step as a standalone operation: given fixed
    positions ``x`` and an acquisition, it minimises

        L(a) = ½‖Φ(a, x) − acquis‖² + regul·‖a‖₁

    over the amplitudes ``a`` only. Useful for refitting amplitudes after
    moving/merging spikes, scoring a fixed support, or warm-starting.

    Parameters
    ----------
    Ny, Nx, gauche, droit, sigma : domain parameters (as in ``create_runner``).
        ``Ny``/``Nx`` are accepted for symmetry with ``create_runner`` but the
        frame shape is taken from ``acquis`` at call time.
    backend : ``'cpp'`` (default, cppoptlib) or ``'ceres'``
    psf : optional ``(kh, kw)`` PSF stamp (see ``create_runner``).
    **kwargs : forwarded to ``optimize_amplitudes`` (e.g. ``lbfgs_maxiter``,
        ``dtype``, ``line_search`` / ``line_search_interpolation``, ``nonneg``).

    Returns
    -------
    run : callable
        ``run(acquis, x, regul, a0=None) -> (a, loss)`` where ``a`` is a ``(K,)``
        numpy array of optimised amplitudes and ``loss`` is the final objective.
    """
    if backend not in ("cpp", "ceres"):
        raise ValueError(f"backend must be 'cpp' or 'ceres', got {backend!r}")

    if backend == "ceres":
        if not _CERES_AVAILABLE:
            raise ImportError(
                "Ceres backend extension `_cpp_sfw_ceres` is not available — "
                "macOS wheels include it; on Linux build from source with "
                "`apt install libceres-dev` then `pip install --no-binary og-smlm og-smlm`."
            )
        from sfw import _cpp_sfw_ceres as _ext
    else:
        if not _CPP_AVAILABLE:
            raise ImportError(
                "C++ backend extension `_cpp_sfw` is not available — "
                "reinstall the wheel via `pip install --force-reinstall og-smlm`."
            )
        from sfw import _cpp_sfw as _ext

    cpp_kwargs = dict(kwargs)
    cpp_kwargs.setdefault("gauche", gauche)
    cpp_kwargs.setdefault("droit", droit)
    cpp_kwargs.setdefault("sigma", sigma)
    if psf is not None:
        import numpy as _np

        cpp_kwargs["psf"] = _np.ascontiguousarray(psf, dtype=_np.float64)

    def _run(acquis, x, regul, a0=None):
        return _ext.optimize_amplitudes(acquis, x, regul, a0=a0, **cpp_kwargs)

    return _run


__all__ = [
    "create_runner",
    "create_amplitude_optimizer",
    "BackgroundEstimate",
    "estimate_background",
    "estimate_psf_sigma",
    "check_sigma",
    "render",
    "astro",
]
