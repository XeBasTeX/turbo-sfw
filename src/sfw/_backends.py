"""Lazy lookup of the compiled solver extensions.

The extensions are imported on demand to keep ``import sfw`` cheap and to avoid
loading libomp eagerly: Ceres pulls in a second libomp (via
libopenblas/libcholmod) which cannot coexist with the one already loaded on
macOS without ``KMP_DUPLICATE_LIB_OK=TRUE``. Deferring the import means users of
just the cpp backend never trigger the clash.
"""

from __future__ import annotations

import importlib.util
from types import ModuleType
from typing import Literal, get_args

Backend = Literal["cpp", "ceres"]
BACKENDS: tuple[str, ...] = get_args(Backend)


def ceres_available() -> bool:
    return importlib.util.find_spec("sfw._cpp_sfw_ceres") is not None


def cpp_available() -> bool:
    return importlib.util.find_spec("sfw._cpp_sfw") is not None


def load_backend(backend: str) -> ModuleType:
    """Return the extension module for ``backend``, or raise a helpful error."""
    if backend not in BACKENDS:
        raise ValueError(f"backend must be 'cpp' or 'ceres', got {backend!r}")
    if backend == "ceres":
        if not ceres_available():
            raise ImportError(
                "Ceres backend extension `_cpp_sfw_ceres` is not available. "
                "macOS wheels include it; on Linux build from source with "
                "`apt install libceres-dev` then `pip install --no-binary og-smlm og-smlm`."
            )
        from sfw import _cpp_sfw_ceres

        return _cpp_sfw_ceres
    if not cpp_available():
        raise ImportError(
            "C++ backend extension `_cpp_sfw` is not available; "
            "reinstall the wheel via `pip install --force-reinstall og-smlm`."
        )
    from sfw import _cpp_sfw

    return _cpp_sfw
