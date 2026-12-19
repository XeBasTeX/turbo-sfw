"""Tests for the ``sfw-reconstruct`` CLI."""

from __future__ import annotations

import numpy as np
import pytest
from _helpers import (
    PEDESTAL_TRUTH,
    closest_dist,
    gaussian_stack,
    make_synth_frame,
    pedestal_stack,
)

N = 32
SIGMA_PX = 1.5
SIGMA = SIGMA_PX / N
SIGMA_PEDESTAL = 0.03  # the pedestal stack from _helpers


def _spots(seed: int, n_spikes: int = 2) -> np.ndarray:
    return np.random.default_rng(seed).uniform(0.2, 0.8, size=(n_spikes, 2))


def _frame(positions: np.ndarray, seed: int) -> np.ndarray:
    # The generator's peak is 1/(2πσ²) ≈ 0.07 here, so 7e-4 noise is ~1 %.
    return make_synth_frame(
        positions, np.ones(len(positions)), N=N, sigma=SIGMA, noise=7e-4, seed=seed
    )


def _write_tiff(path, stack):
    tifffile = pytest.importorskip("tifffile")
    # Specify grayscale explicitly so tifffile does not interpret a short
    # stack as planar RGB.
    tifffile.imwrite(
        str(path),
        np.asarray(stack, dtype=np.float32),
        photometric="minisblack",
        planarconfig="separate",
    )


@pytest.fixture
def main():
    pytest.importorskip("tifffile")
    from sfw.cli import main

    return main


def test_cli_writes_npz(tmp_path, main):
    truths = [_spots(seed) for seed in range(4)]
    stack = np.stack([_frame(pos, seed) for seed, pos in enumerate(truths)])
    # The output directory does not exist yet and must be created.
    inp, out = tmp_path / "stack.tif", tmp_path / "deep" / "er" / "out.npz"
    _write_tiff(inp, stack)

    rc = main(
        [
            str(inp),
            "--output",
            str(out),
            "--sigma",
            f"{SIGMA}",
            "--max-iter",
            "10",
            "--backend",
            "cpp",
            "--n-threads",
            "1",
            "--batch-size",
            "3",
        ]
    )

    assert rc == 0
    data = np.load(out)
    assert set(data.files) == {"a", "x", "pixels", "frame_idx"}
    a, x, frame_idx = data["a"], data["x"], data["frame_idx"]
    # Unit grid: [0, 1] positions are pixel indices scaled by 1 / (N - 1).
    np.testing.assert_allclose(data["pixels"], x * (N - 1), rtol=1e-5, atol=1e-4)
    assert a.dtype == x.dtype == np.float32
    assert a.ndim == 1 and x.ndim == 2 and x.shape[1] == 2 and frame_idx.ndim == 1
    assert len(a) == len(x) == len(frame_idx) > 0
    assert np.all(np.isfinite(a)) and np.all(np.isfinite(x))
    assert np.all((frame_idx >= 0) & (frame_idx < len(stack)))
    assert set(frame_idx) == set(range(len(stack)))
    for i, positions in enumerate(truths):
        for position in positions:
            assert closest_dist(x[frame_idx == i], position) < 3.0 / N


def test_cli_estimates_sigma_when_omitted(tmp_path, main, capsys):
    """Without --sigma/--sigma-px the CLI estimates the PSF width in pixels."""
    inp, out = tmp_path / "stack.tif", tmp_path / "out.npz"
    _write_tiff(inp, gaussian_stack(3, 15, sigma_px=1.5, N=128))

    assert main([str(inp), "-o", str(out), "--n-threads", "1"]) == 0

    printed = capsys.readouterr().out
    sigma_px = float(printed.split("[+] Sigma = ")[1].split()[0])
    assert sigma_px == pytest.approx(1.5, rel=0.1)
    assert len(np.load(out)["a"]) > 0


def test_cli_uses_the_given_sigma(tmp_path, main, capsys):
    inp, out = tmp_path / "stack.tif", tmp_path / "out.npz"
    _write_tiff(inp, [_frame(_spots(0), 0)])

    assert main([str(inp), "-o", str(out), "--sigma", f"{SIGMA}"]) == 0

    printed = capsys.readouterr().out
    assert float(printed.split("[+] Sigma = ")[1].split()[0]) == pytest.approx(
        SIGMA,
        abs=5e-5,  # printed with 4 decimals
    )


def test_cli_subtracts_background(tmp_path, main):
    """The CLI must go through the same background-subtracting pipeline."""
    inp, out = tmp_path / "stack.tif", tmp_path / "out.npz"
    _write_tiff(inp, pedestal_stack(sigma=SIGMA_PEDESTAL))
    assert main([str(inp), "-o", str(out), "--sigma", f"{SIGMA_PEDESTAL}"]) == 0
    data = np.load(out)
    for i in range(4):
        a, x = data["a"][data["frame_idx"] == i], data["x"][data["frame_idx"] == i]
        # Every source is found, and the pedestal adds no detection away from
        # them. Faint split atoms next to a source survive pruning and their
        # number varies with platform FFT/BLAS rounding, so they are not counted.
        for position in PEDESTAL_TRUTH:
            assert closest_dist(x, position) < 1.5 * SIGMA_PEDESTAL, (i, position)
        dists = [min(closest_dist(p, t) for t in PEDESTAL_TRUTH) for p in x]
        assert max(dists) < 2 * SIGMA_PEDESTAL, (i, x)
        assert np.count_nonzero(a > 0.05 * a.max()) == 3, (i, a)


def test_cli_n_frames_limits_the_stack(tmp_path, main):
    stack = np.stack([_frame(_spots(seed), seed) for seed in range(4)])
    inp, out = tmp_path / "stack.tif", tmp_path / "out.npz"
    _write_tiff(inp, stack)

    rc = main([str(inp), "-o", str(out), "--sigma", f"{SIGMA}", "--n-frames", "2"])

    assert rc == 0
    assert set(np.load(out)["frame_idx"]) == {0, 1}


def test_cli_warns_when_frames_hit_the_spike_cap(tmp_path, main, capsys):
    """A cap of one spike on a two-source frame must be surfaced to the user."""
    inp, out = tmp_path / "stack.tif", tmp_path / "out.npz"
    _write_tiff(inp, [_frame(_spots(0), 0)])

    rc = main([str(inp), "-o", str(out), "--sigma", f"{SIGMA}", "--max-iter", "1"])

    assert rc == 0
    assert "reached --max-iter" in capsys.readouterr().err
    assert len(np.load(out)["a"]) == 1


# ── error paths ──────────────────────────────────────────────────────────────


def test_cli_missing_input_returns_2(tmp_path, main, capsys):
    out = tmp_path / "out.npz"
    assert main([str(tmp_path / "nope.tif"), "-o", str(out)]) == 2
    assert "not found" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--n-frames", "0"], "--n-frames: must be > 0"),
        # A negative count used to slice frames off the end silently.
        (["--n-frames", "-1"], "--n-frames: must be > 0"),
        (["--batch-size", "0"], "--batch-size: must be > 0"),
        (["--max-iter", "0"], "--max-iter: must be > 0"),
        (["--n-threads", "-1"], "--n-threads: must be >= 0"),
        (["--lambda-scale", "0"], "--lambda-scale: must be > 0"),
        (["--regul", "-1"], "--regul: must be > 0"),
        (["--regul", "nan"], "--regul: must be > 0"),
    ],
)
def test_cli_rejects_invalid_options(tmp_path, main, capsys, extra, message):
    inp, out = tmp_path / "stack.tif", tmp_path / "out.npz"
    _write_tiff(inp, [_frame(_spots(0), 0)])

    with pytest.raises(SystemExit) as excinfo:
        main([str(inp), "-o", str(out), "--sigma", f"{SIGMA}", *extra])
    # argparse reports bad values on stderr with exit code 2; option conflicts
    # exit with the message itself.
    assert message in f"{excinfo.value.code}\n{capsys.readouterr().err}"
    assert not out.exists()


def test_cli_asks_for_sigma_when_it_cannot_be_estimated(tmp_path, main):
    inp, out = tmp_path / "noise.tif", tmp_path / "out.npz"
    noise = np.random.default_rng(0).normal(0.0, 1.0, (3, 64, 64))
    _write_tiff(inp, noise)

    with pytest.raises(SystemExit, match="Pass --sigma-px explicitly"):
        main([str(inp), "-o", str(out)])


def test_cli_rejects_four_dimensional_tiff(tmp_path, main):
    inp, out = tmp_path / "hyper.tif", tmp_path / "out.npz"
    tifffile = pytest.importorskip("tifffile")
    tifffile.imwrite(str(inp), np.zeros((2, 2, 16, 16), dtype=np.float32))

    with pytest.raises(ValueError, match="2D or 3D"):
        main([str(inp), "-o", str(out), "--sigma", "0.03"])


def test_cli_sigma_px_matches_sigma_in_grid_units(tmp_path, main):
    """--sigma-px is the pixel form of --sigma on the default unit grid."""
    inp = tmp_path / "stack.tif"
    _write_tiff(inp, [_frame(_spots(0), 0)])
    outs = tmp_path / "grid.npz", tmp_path / "px.npz"
    assert main([str(inp), "-o", str(outs[0]), "--sigma", f"{SIGMA}"]) == 0
    assert main([str(inp), "-o", str(outs[1]), "--sigma-px", f"{SIGMA * N}"]) == 0
    np.testing.assert_allclose(np.load(outs[0])["x"], np.load(outs[1])["x"], atol=1e-6)


def test_cli_max_iter_caps_the_detections(tmp_path, main):
    inp, out = tmp_path / "stack.tif", tmp_path / "out.npz"
    _write_tiff(inp, [_frame(_spots(0), 0)])
    assert (
        main([str(inp), "-o", str(out), "--sigma", f"{SIGMA}", "--max-iter", "1"]) == 0
    )
    assert len(np.load(out)["a"]) == 1


@pytest.mark.parametrize(
    "lam_args",
    [
        ["--lambda-scale", "auto"],
        ["--regul", "certificate"],
    ],
)
def test_cli_supports_automatic_lambda(tmp_path, main, lam_args):
    inp, out = tmp_path / "stack.tif", tmp_path / "out.npz"
    _write_tiff(inp, pedestal_stack(n_frames=2, sigma=SIGMA_PEDESTAL))
    rc = main(
        [
            str(inp),
            "-o",
            str(out),
            "--sigma",
            f"{SIGMA_PEDESTAL}",
            "--n-threads",
            "1",
            *lam_args,
        ]
    )
    assert rc == 0
    counts = np.bincount(np.load(out)["frame_idx"], minlength=2)
    assert np.all(counts >= 3) and np.all(counts <= 5), counts
