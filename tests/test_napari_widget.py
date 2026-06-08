"""Smoke test for the napari plugin widget.

Verifies that the magicgui factory builds, runs the C++ backend on a tiny
synthetic stack, and emits two Image layers (per-frame stack + sum
projection) with the expected structure. ``make_napari_viewer`` is provided
by napari's pytest plugin once napari is installed.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("napari")
pytest.importorskip("magicgui")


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


def test_magic_factory_instantiates(make_napari_viewer):
    """magic_factory must resolve all annotations at widget-build time.

    Regression guard: `from __future__ import annotations` together with an
    ``Image`` annotation broke magicgui's runtime type resolution because the
    annotation became a string and magicgui tried to import ``Image`` as a
    module. Building the widget without the viewer test only exercises the
    factory call path.
    """
    from sfw._napari._widget import reconstruct_widget

    make_napari_viewer()  # ensure Qt event loop is available
    widget = reconstruct_widget()
    params = list(widget.__signature__.parameters)
    # Order is meaningful: input → workflow → optimization → render.
    assert params == [
        "image",
        "n_frames",
        "sigma",
        "lambda_scale",
        "max_spikes",
        "q",
        "render_sigma_factor",
        "backend",
    ]
    # widget_init customizations should be present: section labels + helper buttons.
    children_text = [getattr(c, "text", getattr(c, "value", "")) for c in widget]
    assert any("Estimate σ" in str(t) for t in children_text), children_text
    assert any("Preview" in str(t) for t in children_text), children_text
    assert any("Re-render" in str(t) for t in children_text), children_text
    assert sum("──" in str(t) for t in children_text) == 3, children_text


def test_widget_returns_image_layers(make_napari_viewer):
    """Run the widget end-to-end on synthetic data; expect two image layer tuples."""
    from sfw._napari._widget import reconstruct

    viewer = make_napari_viewer()
    layer = viewer.add_image(_synth_stack(), name="synth")

    result, n_ticks, phases = _drain(
        reconstruct(
            image=layer,
            sigma=1.5 / 32,
            lambda_scale=1e-3,
            max_spikes=10,
            n_frames=None,
            q=2,
            render_sigma_factor=4.0,
            backend="cpp",
            state=None,
        )
    )

    # Phase markers (3) + bg ticks (N) + render ticks (N) = 2N + 3.
    assert n_ticks == 2 * 2 + 3
    # Three phase descriptions get yielded as strings before the per-frame ticks.
    assert phases == [
        "Estimating background",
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

    # Regression: contrast_limits must scale with the actual data — not
    # collapse to the sub-pixel Gaussian tail values, which would saturate
    # the layer and hide the reconstruction.
    _, vmax_frames = frames_attrs["contrast_limits"]
    _, vmax_sum = sum_attrs["contrast_limits"]
    assert vmax_frames >= 0.1 * float(frames_data.max()), (
        vmax_frames,
        frames_data.max(),
    )
    assert vmax_sum >= 0.1 * float(sum_data.max()), (vmax_sum, sum_data.max())


def test_widget_rejects_rgb(make_napari_viewer):
    """RGB layers must be rejected up front (would otherwise be misread as a stack)."""
    from sfw._napari._widget import reconstruct

    viewer = make_napari_viewer()
    rgb = np.zeros((8, 8, 3), dtype=np.float32)
    rgb[..., 0] = 0.5
    layer = viewer.add_image(rgb, name="rgb", rgb=True)

    with pytest.raises(ValueError, match="RGB"):
        _drain(
            reconstruct(
                image=layer,
                sigma=1.5 / 32,
                lambda_scale=1e-3,
                max_spikes=4,
                n_frames=None,
                q=2,
                render_sigma_factor=4.0,
                backend="cpp",
                state=None,
            )
        )


def test_rerender_uses_cached_results(make_napari_viewer):
    """After Reconstruct, the state.last_cache is populated and rerender skips bg + SFW.

    Re-running with a different q must produce layers sized to the new q
    without touching the cached SFW results object.
    """
    from types import SimpleNamespace

    from sfw._napari._widget import reconstruct, rerender

    viewer = make_napari_viewer()
    layer = viewer.add_image(_synth_stack(), name="synth")

    state = SimpleNamespace(active_worker=None, last_cache=None)
    result, _, _ = _drain(
        reconstruct(
            image=layer,
            sigma=1.5 / 32,
            lambda_scale=1e-3,
            max_spikes=10,
            n_frames=None,
            q=2,
            render_sigma_factor=4.0,
            backend="cpp",
            state=state,
        )
    )
    (orig_frames, _, _), _ = result
    assert orig_frames.shape == (2, 64, 64)

    cache = state.last_cache
    assert cache is not None
    assert cache["image"] is layer
    assert cache["n_ech_y"] == 32
    assert cache["n_ech_x"] == 32
    assert cache["sigma"] == 1.5 / 32
    cached_results_id = id(cache["results"])

    # Re-render at q=4 reuses the same SFW results object and yields ticks
    # only for the render path (one phase marker + N frame ticks).
    result2, n_ticks, phases = _drain(
        rerender(
            cache["image"],
            cache["results"],
            cache["sigma"],
            cache["n_ech_y"],
            cache["n_ech_x"],
            4,
            4.0,
        )
    )
    assert n_ticks == 2 + 1  # 2 frames + 1 phase marker
    assert phases == ["Rendering frames"]
    (frames2, attrs2, _), (sum2, _, _) = result2
    assert frames2.shape == (2, 32 * 4, 32 * 4)
    assert sum2.shape == (32 * 4, 32 * 4)
    # Re-render must not have replaced the cached SFW results.
    assert id(state.last_cache["results"]) == cached_results_id


def test_backend_choice_grayed_when_ceres_missing(make_napari_viewer, monkeypatch):
    """If Ceres isn't importable, the 'ceres' dropdown row is disabled.

    The relabeled item must still expose ``"ceres"`` via its data role so
    the body's ``chosen_backend == "ceres"`` check can never silently fall
    through to ``cpp`` against an unrecognised label.
    """
    from sfw._napari import _widget
    from sfw._napari._widget import reconstruct_widget

    make_napari_viewer()
    monkeypatch.setattr(_widget, "_CERES_AVAILABLE", False)

    widget = reconstruct_widget()
    combo = widget.backend.native  # QComboBox
    idx = combo.findText("ceres (not installed)")
    assert idx != -1, [combo.itemText(i) for i in range(combo.count())]
    item = combo.model().item(idx)
    assert item is not None and not item.isEnabled()
    # Data role retained as "ceres" so callers can match by value.
    assert combo.itemData(idx) == "ceres"

    # The cpp entry must still be selectable.
    cpp_idx = combo.findText("cpp")
    assert cpp_idx != -1
    assert combo.model().item(cpp_idx).isEnabled()


def test_backend_choice_enabled_when_ceres_present(make_napari_viewer, monkeypatch):
    """If Ceres is importable, both dropdown rows stay enabled."""
    from sfw._napari import _widget
    from sfw._napari._widget import reconstruct_widget

    make_napari_viewer()
    monkeypatch.setattr(_widget, "_CERES_AVAILABLE", True)

    widget = reconstruct_widget()
    combo = widget.backend.native
    for label in ("cpp", "ceres"):
        idx = combo.findText(label)
        assert idx != -1, [combo.itemText(i) for i in range(combo.count())]
        assert combo.model().item(idx).isEnabled()


def test_widget_propagates_source_transform(make_napari_viewer):
    """Output layers must carry the source layer's scale/translate so overlays align."""
    from sfw._napari._widget import reconstruct

    viewer = make_napari_viewer()
    layer = viewer.add_image(_synth_stack(), name="synth")
    # Time scale 2.0, spatial scale 0.5 each, with a non-zero spatial translate.
    layer.scale = (2.0, 0.5, 0.5)
    layer.translate = (0.0, 10.0, 20.0)

    result, _, _ = _drain(
        reconstruct(
            image=layer,
            sigma=1.5 / 32,
            lambda_scale=1e-3,
            max_spikes=10,
            n_frames=None,
            q=2,
            render_sigma_factor=4.0,
            backend="cpp",
            state=None,
        )
    )
    (_, frames_attrs, _), (_, sum_attrs, _) = result

    assert frames_attrs["scale"] == (2.0, 0.25, 0.25)
    assert frames_attrs["translate"] == (0.0, 10.0, 20.0)
    assert sum_attrs["scale"] == (0.25, 0.25)
    assert sum_attrs["translate"] == (10.0, 20.0)
