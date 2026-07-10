"""Type stubs for the pybind11 C++ SFW extension (Eigen + Ceres backend).

The .so module is built from cpp_sfw_ceres.cpp; ty cannot resolve it without
stubs. Argument types are permissive (``Any``) to mirror pybind11's automatic
``SupportsInt | SupportsIndex`` / ``numpy.typing.ArrayLike`` coercion — pybind
validates at call time, the stub just unblocks ty for downstream code.

Only float64 is supported by ``run_sfw``; passing ``dtype='float32'`` raises
``ValueError`` at runtime.
"""

from __future__ import annotations

from typing import Any

class SFWResult:
    a: list[float]
    x: list[float]  # flattened (n_spikes * 2,) row-major
    n_spikes: int
    energy: list[float]
    max_eta: float
    runtime: float

def run_sfw(*args: Any, **kwargs: Any) -> SFWResult: ...
def run_sfw_batch(*args: Any, **kwargs: Any) -> list[SFWResult]: ...
def optimize_amplitudes(*args: Any, **kwargs: Any) -> tuple[Any, float]: ...
def render_splat_batch(*args: Any, **kwargs: Any) -> Any: ...
