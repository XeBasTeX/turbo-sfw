"""Argument checks shared by the public entry points.

Each helper raises ``ValueError`` with a message naming the argument, so every
entry point reports a bad frame, stack or scalar the same way.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt


def as_frame(
    x: npt.ArrayLike,
    name: str = "frame",
    *,
    dtype: npt.DTypeLike | None = None,
    min_size: int = 0,
    finite: bool = False,
) -> np.ndarray:
    """``x`` as a 2-D array, optionally at least ``min_size`` on each side and
    finite."""
    arr = np.asarray(x, dtype=dtype)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2-D (Ny, Nx), got shape {arr.shape}")
    if min(arr.shape) < min_size:
        raise ValueError(
            f"{name} dimensions must be >= {min_size}, got shape {arr.shape}"
        )
    if finite and not np.isfinite(arr).all():
        raise ValueError(f"{name} must contain only finite values")
    return arr


def as_stack(x: npt.ArrayLike, name: str = "stack") -> np.ndarray:
    """``x`` as a non-empty ``(F, Ny, Nx)`` array; a 2-D frame becomes ``F = 1``.

    An ``np.ndarray`` (including a memory map) is viewed, never copied.
    """
    arr = x if isinstance(x, np.ndarray) else np.asarray(x)
    if arr.ndim == 2:
        arr = arr[None]
    if arr.ndim != 3:
        raise ValueError(f"{name} must be 2D or 3D (F, Ny, Nx), got shape {arr.shape}")
    if len(arr) == 0:
        raise ValueError(f"{name} contains no frames")
    return arr


def require_positive(name: str, value: float, *, allow_zero: bool = False) -> float:
    """``value`` as a float, which must be finite and > 0 (>= 0 with
    ``allow_zero``)."""
    v = float(value)
    if not (np.isfinite(v) and (v >= 0.0 if allow_zero else v > 0.0)):
        bound = ">= 0" if allow_zero else "> 0"
        raise ValueError(f"{name} must be finite and {bound}, got {value!r}")
    return v


def require_int(name: str, value: int, *, min_value: int = 0) -> int:
    """``value`` as an int, which must be integral and >= ``min_value``."""
    if int(value) != value or value < min_value:
        raise ValueError(f"{name} must be an int >= {min_value}, got {value!r}")
    return int(value)
