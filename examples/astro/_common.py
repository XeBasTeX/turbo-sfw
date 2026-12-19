"""Helpers shared by the astro example scripts.

The JWST images live outside this repository. Scripts look for them in the
directory named by ``SFW_ASTRO_DATA`` and fall back to a sibling ``ops-astro``
checkout (``../ops-astro/data`` next to this repo).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

DATA_DIR = Path(
    os.environ.get(
        "SFW_ASTRO_DATA",
        Path(__file__).resolve().parents[2].parent / "ops-astro" / "data",
    )
)


def require(path: Path) -> Path:
    """Return ``path``, or exit with a hint on where the data is expected."""
    if not path.exists():
        raise SystemExit(
            f"ERROR: {path} not found. Point SFW_ASTRO_DATA at the ops-astro "
            "data directory, or pass the file explicitly (e.g. --image)."
        )
    return path


def even(n: int) -> int:
    """Largest even integer <= ``n`` (the solver grid needs even sizes)."""
    return n if n % 2 == 0 else n - 1


def rms(r: np.ndarray) -> float:
    return float(np.sqrt(np.mean(r**2)))
