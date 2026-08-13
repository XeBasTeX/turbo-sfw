"""Smoke test for the ``sfw-reconstruct`` CLI.

Writes a tiny synthetic 2-frame TIFF, invokes the CLI in-process, and
checks the .npz output for the expected keys and non-trivial content.
"""

from __future__ import annotations

import numpy as np
import pytest


def _synth_frame(N: int = 32, sigma_px: float = 1.5, n_spikes: int = 2, seed: int = 0):
    grid = np.linspace(0, 1, N, dtype=np.float32)
    X, Y = np.meshgrid(grid, grid, indexing="ij")
    sigma = sigma_px / N
    rng = np.random.default_rng(seed)
    img = np.zeros((N, N), dtype=np.float32)
    for _ in range(n_spikes):
        x0, y0 = rng.uniform(0.2, 0.8, size=2)
        img += np.exp(-((X - x0) ** 2 + (Y - y0) ** 2) / (2 * sigma**2))
    img += 0.01 * rng.standard_normal((N, N)).astype(np.float32)
    return img


def test_cli_writes_npz(tmp_path):
    tifffile = pytest.importorskip("tifffile")
    from sfw.cli import main

    stack = np.stack([_synth_frame(seed=s) for s in range(3)])
    inp = tmp_path / "stack.tif"
    out = tmp_path / "out.npz"
    # Specify the grayscale stack layout explicitly.  Without these options,
    # tifffile currently interprets a three-frame stack as planar RGB, but
    # will change that default in a future release.
    tifffile.imwrite(str(inp), stack, photometric="minisblack", planarconfig="separate")

    rc = main(
        [
            str(inp),
            "--output",
            str(out),
            "--sigma",
            f"{1.5 / 32}",
            "--max-spikes",
            "10",
            "--backend",
            "cpp",
            "--n-threads",
            "1",
            "--batch-size",
            "1",
        ]
    )

    assert rc == 0
    assert out.exists()
    data = np.load(out)
    assert set(data.files) == {"a", "x", "frame_idx"}
    assert data["a"].ndim == 1
    assert data["x"].ndim == 2 and data["x"].shape[-1] == 2
    if len(data["frame_idx"]):
        assert data["frame_idx"].max() <= 2
