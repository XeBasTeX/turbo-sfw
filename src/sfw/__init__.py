"""
sfw — Sliding Frank-Wolfe for 2D SMLM reconstruction.

Backends
--------
The **C++ backends** (``_cpp_sfw`` cppoptlib / ``_cpp_sfw_ceres`` Ceres) are the
solver. Describe the physical domain with a ``Grid``, then use ``create_runner``
to get a per-frame callable::

    grid = sfw.Grid.unit(Nx)      # the normalised [0, 1]^2 domain
    run = sfw.create_runner(grid, sigma, backend='cpp')
    result = run(acquis, regul)   # SFWResult(a, x, n_spikes, energy, max_eta, runtime)

    run = sfw.create_runner(grid, sigma, backend='ceres')

To optimise amplitudes for a fixed set of positions (the SFW convex step)::

    opt = sfw.create_amplitude_optimizer(grid, sigma)
    a, loss = opt(acquis, x, regul)   # x is (K, 2); a is (K,)

Rectangular frames (``Ny != Nx``) are supported. The frame shape is read from
``acquis`` at call time; the ``Grid`` supplies only origin and pixel pitch.

.. deprecated::
    The ``(Ny, Nx, gauche, droit, sigma)`` signature still works and emits a
    ``DeprecationWarning``. Migrate with
    ``Grid.from_bounds(gauche, droit, Nx)``.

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
import warnings

from sfw import astro, render
from sfw.background import BackgroundEstimate, estimate_background
from sfw.grid import Grid
from sfw.psf import check_sigma, estimate_psf_sigma

# The C++ extensions are imported lazily inside create_runner to keep
# `import sfw` cheap and to avoid loading libomp eagerly: Ceres pulls in a
# second libomp (via libopenblas/libcholmod) which cannot coexist with the
# one already loaded on macOS without KMP_DUPLICATE_LIB_OK=TRUE; deferring the
# import means users of just the cpp backend never trigger the clash.
_CPP_AVAILABLE = importlib.util.find_spec("sfw._cpp_sfw") is not None
_CERES_AVAILABLE = importlib.util.find_spec("sfw._cpp_sfw_ceres") is not None


def _frame_width(acquis) -> int:
    """Column count of an acquisition, without importing numpy eagerly."""
    shape = getattr(acquis, "shape", None)
    if shape is None:
        import numpy as _np

        shape = _np.shape(acquis)
    if len(shape) != 2:
        raise ValueError(f"acquis must be 2-D (Ny, Nx), got shape {tuple(shape)}")
    return int(shape[1])


_LEGACY_ORDER = ("Ny", "Nx", "gauche", "droit", "sigma")


def _resolve_grid(caller: str, args: tuple, kwargs: dict) -> tuple[Grid, float]:
    """Return ``(grid, sigma)`` from either calling convention.

    Current: ``f(grid, sigma, ...)``. Deprecated: ``f(Ny, Nx, gauche, droit,
    sigma, ...)``, positionally or by keyword — the README and docstrings
    documented the positional form, so it has to keep working. Consumes the
    arguments it recognises from ``kwargs`` in place.
    """
    grid = kwargs.pop("grid", None)
    if args and isinstance(args[0], Grid):
        grid, args = args[0], args[1:]
    elif grid is not None and not isinstance(grid, Grid):
        raise TypeError(f"{caller}(grid=...) expects a Grid, got {type(grid).__name__}")

    if grid is not None:
        if len(args) > 1:
            raise TypeError(
                f"{caller}() takes at most 2 positional arguments (grid, sigma), "
                f"got {len(args) + 1}"
            )
        sigma = args[0] if args else kwargs.pop("sigma", None)
        if sigma is None:
            raise TypeError(f"{caller}() missing required argument: 'sigma'")
        return grid, float(sigma)

    # Deprecated (Ny, Nx, gauche, droit, sigma) form.
    legacy = dict(zip(_LEGACY_ORDER, args, strict=False))
    if len(args) > len(_LEGACY_ORDER):
        raise TypeError(
            f"{caller}() takes at most {len(_LEGACY_ORDER)} positional arguments, "
            f"got {len(args)}"
        )
    for name in _LEGACY_ORDER:
        if name in kwargs:
            if name in legacy:
                raise TypeError(f"{caller}() got multiple values for '{name}'")
            legacy[name] = kwargs.pop(name)
    missing = [n for n in _LEGACY_ORDER if n not in legacy]
    if missing:
        raise TypeError(f"{caller}() missing required arguments: {missing}")

    warnings.warn(
        f"{caller}(Ny, Nx, gauche, droit, sigma) is deprecated; pass a Grid "
        f"instead: {caller}(Grid.from_bounds(gauche, droit, Nx), sigma). "
        "Ny was already unused — the frame shape is read from `acquis`.",
        DeprecationWarning,
        stacklevel=3,
    )
    return (
        Grid.from_bounds(legacy["gauche"], legacy["droit"], int(legacy["Nx"])),
        float(legacy["sigma"]),
    )


def create_runner(*args, backend: str = "cpp", psf=None, **kwargs):
    """Return a per-frame SFW callable for the chosen backend.

    Parameters
    ----------
    grid : :class:`sfw.Grid`
        Physical domain (origin + pixel pitch). The per-frame ``(gauche, droit)``
        the backend wants is derived from the acquisition's width at call time.
    sigma : float
        Gaussian PSF standard deviation, in ``grid`` units. See
        :meth:`sfw.Grid.sigma_from_px` to convert from pixels.
    backend : ``'cpp'`` (default, cppoptlib) or ``'ceres'``
    psf : optional ``(kh, kw)`` PSF stamp (numpy array). When given, the forward
        model convolves with this kernel instead of the analytic Gaussian, and
        ``sigma`` only sets the ``merge_dist`` default. The stamp's pixel scale
        must match the acquisition.
    **kwargs :
        forwarded to ``run_sfw`` (e.g. ``max_spikes``). Passing ``gauche`` or
        ``droit`` here overrides what ``grid`` derives.

    Returns
    -------
    run : callable
        ``run(acquis, regul) -> SFWResult``

    .. deprecated::
        The ``(Ny, Nx, gauche, droit, sigma)`` signature still works and warns.
    """
    grid, sigma = _resolve_grid("create_runner", args, kwargs)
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
    cpp_kwargs.setdefault("sigma", sigma)
    if psf is not None:
        import numpy as _np

        cpp_kwargs["psf"] = _np.ascontiguousarray(psf, dtype=_np.float64)

    def _run(acquis, regul):
        # Bounds depend on the frame width, so they are resolved per call.
        bounds = grid.as_kwargs(_frame_width(acquis))
        return _ext.run_sfw(acquis, regul, max_spikes, **{**bounds, **cpp_kwargs})

    return _run


def create_amplitude_optimizer(*args, backend: str = "cpp", psf=None, **kwargs):
    """Return a callable that optimises amplitudes for fixed positions.

    This exposes the SFW convex step as a standalone operation: given fixed
    positions ``x`` and an acquisition, it minimises

        L(a) = ½‖Φ(a, x) − acquis‖² + regul·‖a‖₁

    over the amplitudes ``a`` only. Useful for refitting amplitudes after
    moving/merging spikes, scoring a fixed support, or warm-starting.

    Parameters
    ----------
    grid, sigma : domain parameters (as in :func:`create_runner`).
    backend : ``'cpp'`` (default, cppoptlib) or ``'ceres'``
    psf : optional ``(kh, kw)`` PSF stamp (see ``create_runner``).
    **kwargs : forwarded to ``optimize_amplitudes`` (e.g. ``lbfgs_maxiter``,
        ``dtype``, ``line_search`` / ``line_search_interpolation``, ``nonneg``).

    Returns
    -------
    run : callable
        ``run(acquis, x, regul, a0=None) -> (a, loss)`` where ``a`` is a ``(K,)``
        numpy array of optimised amplitudes and ``loss`` is the final objective.

    .. deprecated::
        The ``(Ny, Nx, gauche, droit, sigma)`` signature still works and warns.
    """
    grid, sigma = _resolve_grid("create_amplitude_optimizer", args, kwargs)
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
    cpp_kwargs.setdefault("sigma", sigma)
    if psf is not None:
        import numpy as _np

        cpp_kwargs["psf"] = _np.ascontiguousarray(psf, dtype=_np.float64)

    def _run(acquis, x, regul, a0=None):
        # Bounds depend on the frame width, so they are resolved per call.
        bounds = grid.as_kwargs(_frame_width(acquis))
        return _ext.optimize_amplitudes(
            acquis, x, regul, a0=a0, **{**bounds, **cpp_kwargs}
        )

    return _run


__all__ = [
    "BackgroundEstimate",
    "Grid",
    "astro",
    "check_sigma",
    "create_amplitude_optimizer",
    "create_runner",
    "estimate_background",
    "estimate_psf_sigma",
    "render",
]
