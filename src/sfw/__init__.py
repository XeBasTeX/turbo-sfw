"""sfw: Sliding Frank-Wolfe for 2D SMLM reconstruction (``pip install og-smlm``).

One frame::

    import sfw

    grid = sfw.Grid.unit(frame.shape[1])            # positions in [0, 1]
    psf = sfw.GaussianPSF(sigma_px=1.5)
    run = sfw.create_runner(grid, psf)
    sub, regul = sfw.prepare_frame(frame, regul="auto", psf=psf)
    rec = run(sub, regul)                           # -> sfw.Reconstruction
    rec.positions, rec.a, rec.to_pixels(), rec.stop_reason

A whole stack (what the CLI and napari plugin run)::

    rec = sfw.reconstruct_stack(stack, sfw.GaussianPSF(1.5), lambda_scale="auto")
    image = sfw.render.splat(rec, upsample=8, sigma_px=0.2)

Units: positions are in :class:`Grid` units; PSF and render widths are in
source pixels (a bare float ``psf`` is a width in grid units); amplitudes and
λ are in the units of the data.

Modules: :mod:`sfw.render` (rendering), :mod:`sfw.astro` (FITS / JWST helpers,
imported on first use; ``pip install og-smlm[astro]`` for stpsf).
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

from sfw import render
from sfw.background import BackgroundEstimate, estimate_background
from sfw.grid import Grid
from sfw.pipeline import (
    DEFAULT_LAMBDA_SCALE,
    FrameBatch,
    StackReconstruction,
    iter_reconstruct_stack,
    prepare_frame,
    reconstruct_stack,
)
from sfw.psf import (
    GaussianPSF,
    KernelPSF,
    SigmaCheck,
    check_sigma,
    estimate_psf_sigma,
    fit_gaussian_sigma,
)
from sfw.regularization import (
    DEFAULT_ALPHA,
    LambdaMethod,
    estimate_lambda,
    estimate_lambda_scale,
)
from sfw.result import Reconstruction
from sfw.solver import (
    DEFAULT_MAX_ITER,
    AmplitudeOptimizer,
    Runner,
    SolverOptions,
    create_amplitude_optimizer,
    create_runner,
)

if TYPE_CHECKING:
    from sfw import astro


def __getattr__(name: str):
    # astro is domain-specific and optional: load it on first access.
    if name == "astro":
        return importlib.import_module("sfw.astro")
    raise AttributeError(f"module 'sfw' has no attribute {name!r}")


__all__ = [
    "DEFAULT_ALPHA",
    "DEFAULT_LAMBDA_SCALE",
    "DEFAULT_MAX_ITER",
    "AmplitudeOptimizer",
    "BackgroundEstimate",
    "FrameBatch",
    "GaussianPSF",
    "Grid",
    "KernelPSF",
    "LambdaMethod",
    "Reconstruction",
    "Runner",
    "SigmaCheck",
    "SolverOptions",
    "StackReconstruction",
    "astro",
    "check_sigma",
    "create_amplitude_optimizer",
    "create_runner",
    "estimate_background",
    "estimate_lambda",
    "estimate_lambda_scale",
    "estimate_psf_sigma",
    "fit_gaussian_sigma",
    "iter_reconstruct_stack",
    "prepare_frame",
    "reconstruct_stack",
    "render",
]
