"""Tests for the napari plugin widget."""

from __future__ import annotations

import numpy as np
import pytest

import sfw

pytest.importorskip("napari")
pytest.importorskip("magicgui")

pytestmark = pytest.mark.gui


def _synth_stack(n_frames: int = 2, N: int = 32, sigma_px: float = 1.5) -> np.ndarray:
    """Two-spike-per-frame Gaussian acquisitions, [0, 1] grid."""
    grid = np.linspace(0, 1, N, dtype=np.float32)
    X, Y = np.meshgrid(grid, grid, indexing="ij")
    sigma = sigma_px / N
    rng = np.random.default_rng(0)
    stack = np.empty((n_frames, N, N), dtype=np.float32)
    for f in range(n_frames):
        img = np.zeros((N, N), dtype=np.float32)
        for _ in range(2):
            x0, y0 = rng.uniform(0.2, 0.8, size=2)
            img += np.exp(-((X - x0) ** 2 + (Y - y0) ** 2) / (2 * sigma**2))
        img += 0.01 * rng.standard_normal((N, N)).astype(np.float32)
        stack[f] = img
    return stack


def _drain(gen):
    """Run a generator to completion; return (value, n_ticks, phases) tuple."""
    n_ticks = 0
    phases = []
    while True:
        try:
            val = next(gen)
            n_ticks += 1
            if isinstance(val, str):
                phases.append(val)
        except StopIteration as stop:
            return stop.value, n_ticks, phases


def _reconstruct_synth(layer, *, on_solved=None):
    """Run the standard small reconstruction used by widget behavior tests."""
    from sfw._napari._widget import reconstruct

    return _drain(
        reconstruct(
            image=layer,
            sigma_px=1.5,
            lambda_scale=3.0,
            max_iter=10,
            n_frames=None,
            q=2,
            render_sigma_factor=4.0,
            backend="cpp",
            on_solved=on_solved,
        )
    )


def test_widget_instantiates(qapp):
    """Build the widget to catch annotations that magicgui cannot resolve."""
    from sfw._napari._widget import reconstruct_widget

    widget = reconstruct_widget()
    params = list(widget.__signature__.parameters)
    # Order is meaningful: input → workflow → optimization → render.
    assert params == [
        "image",
        "n_frames",
        "sigma_px",
        "lambda_scale",
        "max_iter",
        "q",
        "render_sigma_factor",
        "backend",
    ]
    # Section labels and helper buttons should be present.
    children_text = [getattr(c, "text", getattr(c, "value", "")) for c in widget]
    assert any("Estimate σ" in str(t) for t in children_text), children_text
    assert any("Preview" in str(t) for t in children_text), children_text
    assert any("Re-render" in str(t) for t in children_text), children_text
    assert sum("──" in str(t) for t in children_text) == 3, children_text


def test_widget_returns_image_layers():
    """Run the widget end-to-end on synthetic data; expect two image layer tuples."""
    from napari.layers import Image

    layer = Image(_synth_stack(), name="synth")
    result, n_ticks, phases = _reconstruct_synth(layer)

    # Phase markers (2) + solve ticks (N) + render ticks (N) = 2N + 2.
    assert n_ticks == 2 * 2 + 2
    # Two phase descriptions get yielded as strings before the per-frame ticks.
    assert phases == [
        "Running SFW solver",
        "Rendering frames",
    ]
    assert isinstance(result, list) and len(result) == 2
    (frames_data, frames_attrs, frames_type), (sum_data, sum_attrs, sum_type) = result
    # Per-frame super-res stack: (n_frames, N·q, N·q), follows the slider.
    assert frames_type == "image"
    assert frames_data.shape == (2, 32 * 2, 32 * 2), frames_data.shape
    assert frames_data.dtype == np.float32
    # Layer names should carry the source layer name forward.
    assert "synth" in frames_attrs["name"], frames_attrs["name"]
    assert "synth" in sum_attrs["name"], sum_attrs["name"]
    # Accumulated sum projection: (N·q, N·q), hidden by default.
    assert sum_type == "image"
    assert sum_data.shape == (32 * 2, 32 * 2), sum_data.shape
    assert sum_data.dtype == np.float32
    assert sum_attrs.get("visible") is False
    # Sum should be non-trivial (we seeded spikes per frame).
    assert sum_data.sum() > 0

    # Contrast limits should follow the data. Using Gaussian tail values here
    # would saturate the layer and hide the reconstruction.
    _, vmax_frames = frames_attrs["contrast_limits"]
    _, vmax_sum = sum_attrs["contrast_limits"]
    assert vmax_frames >= 0.1 * float(frames_data.max()), (
        vmax_frames,
        frames_data.max(),
    )
    assert vmax_sum >= 0.1 * float(sum_data.max()), (vmax_sum, sum_data.max())


def test_widget_rejects_rgb():
    """RGB layers must be rejected up front (would otherwise be misread as a stack)."""
    from napari.layers import Image

    from sfw._napari._widget import reconstruct

    rgb = np.zeros((8, 8, 3), dtype=np.float32)
    rgb[..., 0] = 0.5
    layer = Image(rgb, name="rgb", rgb=True)

    with pytest.raises(ValueError, match="RGB"):
        _drain(
            reconstruct(
                image=layer,
                sigma_px=1.5,
                lambda_scale=3.0,
                max_iter=4,
                n_frames=None,
                q=2,
                render_sigma_factor=4.0,
                backend="cpp",
            )
        )


def test_rerender_uses_cached_results():
    """Re-render at a new scale from the results handed to ``on_solved``."""
    from napari.layers import Image

    from sfw._napari._widget import rerender

    layer = Image(_synth_stack(), name="synth")
    solved = []
    result, _, _ = _reconstruct_synth(layer, on_solved=solved.append)
    (orig_frames, _, _), _ = result
    assert orig_frames.shape == (2, 64, 64)
    assert len(solved) == 1 and len(solved[0]) == 2
    assert all(isinstance(r, sfw.Reconstruction) for r in solved[0])

    # Re-rendering yields ticks only for the render path (one phase marker +
    # one per frame).
    result2, n_ticks, phases = _drain(rerender(layer, solved[0], 1.5, 4, 4.0))
    assert n_ticks == 2 + 1
    assert phases == ["Rendering frames"]
    (frames2, _, _), (sum2, _, _) = result2
    assert frames2.shape == (2, 32 * 4, 32 * 4)
    assert sum2.shape == (32 * 4, 32 * 4)


def test_widget_keeps_state_per_instance(qapp):
    """Two widgets must not share run state (it used to be module-global)."""
    from sfw._napari._widget import ReconstructWidget

    first, second = ReconstructWidget(), ReconstructWidget()
    first._cache = object()  # ty: ignore[invalid-assignment]
    assert second._cache is None
    assert not first.busy and not second.busy


@pytest.mark.parametrize("ceres_available", [False, True])
def test_backend_choice_reflects_ceres_availability(qapp, monkeypatch, ceres_available):
    """Gray out the Ceres option only when its extension is unavailable."""
    from sfw._napari import _widget
    from sfw._napari._widget import reconstruct_widget

    monkeypatch.setattr(_widget, "_CERES_AVAILABLE", ceres_available)

    combo = reconstruct_widget().backend.native  # QComboBox
    label = "ceres" if ceres_available else "ceres (not installed)"
    idx = combo.findText(label)
    assert idx != -1, [combo.itemText(i) for i in range(combo.count())]
    item = combo.model().item(idx)
    assert item is not None and item.isEnabled() == ceres_available
    # Data role stays "ceres" so callers can match by value.
    assert combo.itemData(idx) == "ceres"

    # The cpp entry must always be selectable.
    cpp_idx = combo.findText("cpp")
    assert cpp_idx != -1
    assert combo.model().item(cpp_idx).isEnabled()


def test_widget_propagates_source_transform():
    """Output layers must carry the source layer's scale/translate so overlays align."""
    from napari.layers import Image

    layer = Image(_synth_stack(), name="synth")
    # Time scale 2.0, spatial scale 0.5 each, with a non-zero spatial translate.
    layer.scale = np.array([2.0, 0.5, 0.5])
    layer.translate = (0.0, 10.0, 20.0)

    result, _, _ = _reconstruct_synth(layer)
    (_, frames_attrs, _), (_, sum_attrs, _) = result

    # One source pixel spans (N*q - 1)/(N - 1) render pixels (N=32, q=2).
    step = 0.5 * 31 / 63
    assert frames_attrs["scale"] == pytest.approx((2.0, step, step))
    assert frames_attrs["translate"] == (0.0, 10.0, 20.0)
    assert sum_attrs["scale"] == pytest.approx((step, step))
    assert sum_attrs["translate"] == (10.0, 20.0)


@pytest.mark.parametrize(("Ny", "Nx"), [(32, 32), (24, 40)])
@pytest.mark.parametrize("q", [2, 4])
def test_rendered_atom_overlays_its_source_pixel(Ny, Nx, q):
    """A rendered atom must land on its source pixel anywhere in the frame.

    The layers used to be scaled by exactly 1/q, which stretched the render
    away from the source: by 0.75 px at column 60 of a 64-px frame with q=4.
    """
    from napari.layers import Image

    from sfw._napari._widget import rerender

    src_r, src_c = Ny - 3, Nx - 3  # far corner, where the stretch was worst
    yy, xx = np.mgrid[:Ny, :Nx]
    frame = np.exp(-((yy - src_r) ** 2 + (xx - src_c) ** 2) / (2 * 1.5**2))
    run = sfw.create_runner(sfw.Grid.unit(Nx), sfw.GaussianPSF(1.5), max_iter=10)
    result = run(frame, 1e-3)
    layer = Image(frame[None], name="spot")
    layer.scale = np.array([1.0, 0.7, 0.7])
    layer.translate = np.array([0.0, 5.0, -3.0])

    layers, _, _ = _drain(rerender(layer, [result], 1.5, q, 8.0))
    data, attrs, _ = layers[0]
    peak = np.array(np.unravel_index(np.argmax(data[0]), data[0].shape))
    world = np.array(attrs["translate"][1:]) + peak * np.array(attrs["scale"][1:])
    expected = np.array(layer.translate[1:]) + np.array([src_r, src_c]) * 0.7
    # Within one render pixel (argmax quantisation).
    assert np.all(np.abs(world - expected) <= np.array(attrs["scale"][1:]))
