"""
sfw — Sliding Frank-Wolfe for 2D SMLM reconstruction.

Backend hierarchy
-----------------
The **C++ backends** (``_cpp_sfw`` / ``_cpp_sfw_ceres``) are the fast path
used in production runs. JAX and PyTorch backends are provided for
benchmarking and as reference implementations.

Use ``create_runner`` to get a per-frame callable regardless of backend::

    run = sfw.create_runner(Ny, Nx, gauche, droit, sigma, backend='cpp')
    result = run(acquis, regul)   # SFWResult(a, x, n_spikes, nrj, max_eta, runtime)

    run = sfw.create_runner(Ny, Nx, gauche, droit, sigma, backend='jax')
    run = sfw.create_runner(Ny, Nx, gauche, droit, sigma, backend='torch')

Rectangular frames are supported by the cpp/ceres and JAX backends (the
torch backend assumes ``Ny == Nx``). Pass ``Ny == Nx`` for square frames.

Install matrix
--------------
- ``pip install og-smlm``           → C++ backend (default)
- ``pip install og-smlm[jax]``      → + JAX benchmarking backend
- ``pip install og-smlm[torch]``    → + PyTorch reference backend, rendering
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

# C++ extensions and the torch/jax backends are imported lazily on first use
# (see __getattr__ below) to keep `import sfw` cheap and to avoid loading
# libomp eagerly. Two libomp copies — torch's bundled one and Homebrew's,
# pulled in transitively by Ceres via libopenblas/libcholmod — cannot
# coexist on macOS without KMP_DUPLICATE_LIB_OK=TRUE; deferring both imports
# means users of just the cpp backend never trigger the clash.
_CPP_AVAILABLE = importlib.util.find_spec("sfw._cpp_sfw") is not None
_CERES_AVAILABLE = importlib.util.find_spec("sfw._cpp_sfw_ceres") is not None
_TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None
_JAX_AVAILABLE = importlib.util.find_spec("jax") is not None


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
        square frames.  The cpp/ceres and JAX backends support rectangular
        frames; the torch backend assumes square.
    backend : ``'cpp'`` (default), ``'ceres'``, ``'jax'``, or ``'torch'``
    psf : optional ``(kh, kw)`` PSF stamp (numpy array). When given, the forward
        model convolves with this kernel instead of the analytic Gaussian, and
        ``sigma`` only sets the ``merge_dist`` default. **C++ only** (``cpp`` /
        ``ceres``); passing it with ``jax`` / ``torch`` raises NotImplementedError.
        The stamp's pixel scale must match the acquisition.
    **kwargs :
        cpp/ceres — forwarded to ``run_sfw`` (e.g. ``max_spikes``)
        JAX   — forwarded to ``make_sfw_static`` (e.g. ``max_spikes``, ``lbfgs_maxiter``)
        torch — ``nIter`` (default 20)

    Returns
    -------
    run : callable
        ``run(acquis, regul) -> SFWResult``
    """
    if psf is not None and backend not in ("cpp", "ceres"):
        raise NotImplementedError(
            f"custom psf= is only supported by the C++ backends ('cpp', 'ceres'),"
            f" not {backend!r}. Fit an effective Gaussian sigma instead "
            "(see sfw.astro.fit_gaussian_sigma)."
        )
    if backend in ("cpp", "ceres"):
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

    if backend == "jax":
        if not _JAX_AVAILABLE:
            raise ImportError(
                "JAX backend requires jax and optax — install with `pip install og-smlm[jax]`"
            )
        from sfw.jax_sfw import make_sfw_static as _make_sfw_static

        kwargs.setdefault("max_spikes", 160)
        return _make_sfw_static(Ny, Nx, gauche, droit, sigma, **kwargs)

    if backend == "torch":
        if not _TORCH_AVAILABLE:
            raise ImportError(
                "torch backend requires PyTorch — install with `pip install og-smlm[torch]`"
            )
        if Ny != Nx:
            raise ValueError(
                "torch backend requires square frames (Ny == Nx); "
                "use backend='cpp' or 'jax' for rectangular data."
            )
        from sfw.torch_sfw import SFW as _SFW
        from sfw.torch_sfw import Domain2D as _Domain2D

        nIter = kwargs.pop("nIter", 20)
        domain = _Domain2D(gauche, droit, Nx, sigma)

        def _run(acquis, regul):
            return _SFW(acquis, domain, regul=regul, nIter=nIter, printInline=False)

        return _run

    raise ValueError(
        f"backend must be 'cpp', 'ceres', 'jax', or 'torch', got {backend!r}"
    )


# name -> (module path, requires torch?, requires jax?). `run_jax` lives in
# sfw.runners but only needs JAX at call time (sfw.runners itself is torch-free
# after the lazy refactor); the torch flag stays False for it.
_LAZY_EXPORTS = {
    "Domain2D": ("sfw.torch_sfw", True, False),
    "Mesure2D": ("sfw.torch_sfw", True, False),
    "SFW": ("sfw.torch_sfw", True, False),
    "FrameResult": ("sfw.runners", False, False),
    "run_cpu": ("sfw.runners", True, False),
    "run_gpu": ("sfw.runners", True, False),
    "run_jax": ("sfw.runners", False, True),
    "SFWResult": ("sfw.jax_sfw", False, True),
    "make_sfw_static": ("sfw.jax_sfw", False, True),
    "make_sfw_dynamic": ("sfw.jax_sfw", False, True),
    "make_sfw_parallel": ("sfw.jax_sfw", False, True),
}


def __getattr__(name: str):
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module 'sfw' has no attribute {name!r}")
    module_path, needs_torch, needs_jax = _LAZY_EXPORTS[name]
    if needs_torch and not _TORCH_AVAILABLE:
        raise ImportError(
            f"sfw.{name} requires PyTorch — install with `pip install og-smlm[torch]`"
        )
    if needs_jax and not _JAX_AVAILABLE:
        raise ImportError(
            f"sfw.{name} requires JAX — install with `pip install og-smlm[jax]`"
        )
    import importlib

    module = importlib.import_module(module_path)
    value = getattr(module, name)
    globals()[name] = value
    return value


__all__ = [
    # Backend selection
    "create_runner",
    # PyTorch backend
    "Domain2D",
    "Mesure2D",
    "SFW",
    # JAX backend
    "SFWResult",
    "make_sfw_dynamic",
    "make_sfw_static",
    "make_sfw_parallel",
    # Utilities
    "BackgroundEstimate",
    "estimate_background",
    "estimate_psf_sigma",
    "check_sigma",
    "render",
    "astro",
    # Runners
    "FrameResult",
    "run_cpu",
    "run_gpu",
    "run_jax",
]
