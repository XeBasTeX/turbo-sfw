"""magicgui widget for the OG-SMLM napari plugin.

Takes an Image layer (a TIFF stack) plus a few hyperparameters and adds
two new Image layers:

- "SFW super-res (per-frame)" — 3D, follows the time slider
- "SFW super-res (sum)" — 2D accumulated projection, hidden by default

The compute runs inside a ``napari.qt.threading.thread_worker`` so the UI
stays responsive during background estimation, the SFW batch call, and
the per-frame render. Reconstruction is a generator that yields once per
rendered frame, driving the napari progress bar.

Heavy imports (the C++ extension, sfw.background, the threading helpers)
are deferred to the function body so napari can introspect the manifest
without paying for the solver setup.
"""

import importlib.util
import logging
import weakref
from collections.abc import Generator
from types import SimpleNamespace
from typing import cast

import numpy as np
from magicgui import magic_factory
from napari.layers import Image
from napari.types import LayerDataTuple

logger = logging.getLogger(__name__)

_CERES_AVAILABLE = importlib.util.find_spec("sfw._cpp_sfw_ceres") is not None


# Per-widget run state (active worker + cached reconstruction). magic_factory
# doesn't pass the widget into the wrapped function, so we keep a
# WeakKeyDictionary keyed by widget plus a weakref to the most recently
# initialised widget for the body to look up. Multiple concurrent widget
# instances technically still share the same "most recent" pointer for the
# body, but each widget's state object is independent and is GC'd with the
# widget — which is what matters for callbacks captured by the helper buttons
# (Estimate σ, Preview, Re-render) since those have widget via closure.
_widget_states: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_last_widget_ref: weakref.ref | None = None


def _new_widget_state(widget):
    state = SimpleNamespace(active_worker=None, last_cache=None)
    _widget_states[widget] = state
    return state


def _current_widget_state():
    """Return the WidgetState for the most recently built widget, or None."""
    if _last_widget_ref is None:
        return None
    widget = _last_widget_ref()
    if widget is None:
        return None
    return _widget_states.get(widget)


def _widget_init(widget) -> None:
    """Customize the magicgui form: section headers, helper buttons, state hook.

    Called once when the widget is constructed. Inserts visual section
    dividers between parameter groups, adds "Estimate σ" and "Preview"
    helper buttons, and pins the widget instance for the body to flip the
    call-button label during a run.
    """
    from magicgui.widgets import Label, PushButton
    from napari.utils import notifications

    from sfw.psf import estimate_psf_sigma

    global _last_widget_ref
    _last_widget_ref = weakref.ref(widget)
    state = _new_widget_state(widget)

    # Section headers — insert from the bottom up so each index stays valid.
    widget.insert(widget.index("q"), Label(value="── Render ──"))
    widget.insert(widget.index("sigma"), Label(value="── Optimization ──"))
    widget.insert(widget.index("n_frames"), Label(value="── Workflow ──"))

    # "Estimate σ" helper, right under the σ field.
    estimate_btn = PushButton(text="Estimate σ from image")

    def _on_estimate() -> None:
        img = widget.image.value
        if img is None:
            notifications.show_warning("Select an image layer first.")
            return
        raw = img.data
        # Slice BEFORE casting — on a multi-thousand-frame TIFF, casting the
        # whole layer to float64 first would balloon to many GB just to feed
        # 10 frames into estimate_psf_sigma.
        if raw.ndim == 2:
            frames = [np.asarray(raw, dtype=np.float64)]
        elif raw.ndim == 3:
            frames = [np.asarray(f, dtype=np.float64) for f in raw[:10]]
        else:
            notifications.show_error("Cannot estimate σ from this layer.")
            return
        sigma_est_px = estimate_psf_sigma(frames)
        if sigma_est_px is None:
            notifications.show_warning(
                "Could not estimate σ — no clear isolated spots found."
            )
            return
        # estimate_psf_sigma returns pixels; widget field is normalised by the
        # column-axis size (isotropic pitch convention — see render module).
        n_spatial = int(raw.shape[-1])
        sigma_norm = float(sigma_est_px) / n_spatial
        widget.sigma.value = sigma_norm
        notifications.show_info(
            f"Estimated PSF σ ≈ {sigma_est_px:.2f} px ({sigma_norm:.4f} norm.)"
        )

    estimate_btn.clicked.connect(_on_estimate)
    widget.insert(widget.index("sigma") + 1, estimate_btn)

    # "Preview (first frame)" helper near the bottom — runs with n_frames=1
    # without permanently changing the form.
    preview_btn = PushButton(text="Preview (first frame)")

    def _on_preview() -> None:
        if state.active_worker is not None and getattr(
            state.active_worker, "is_running", False
        ):
            notifications.show_warning("A reconstruction is already in progress.")
            return
        saved = widget.n_frames.value
        widget.n_frames.value = 1
        try:
            widget()
        finally:
            widget.n_frames.value = saved

    preview_btn.clicked.connect(_on_preview)
    widget.append(preview_btn)

    # "Re-render" — uses the cached SFW results from the most recent
    # Reconstruct, re-running only the render path with the current q and
    # render-sharpness values. Skips background estimation + SFW solver.
    rerender_btn = PushButton(text="Re-render (latest results)")

    def _on_rerender() -> None:
        from napari.qt.threading import thread_worker
        from napari.viewer import current_viewer

        if state.last_cache is None:
            notifications.show_warning(
                "No cached reconstruction yet — click Reconstruct first."
            )
            return
        if state.active_worker is not None and getattr(
            state.active_worker, "is_running", False
        ):
            notifications.show_warning("A reconstruction is already in progress.")
            return

        viewer = current_viewer()
        cached_image = state.last_cache["image"]
        cached_results = state.last_cache["results"]
        cached_sigma = state.last_cache["sigma"]
        cached_ny = state.last_cache["n_ech_y"]
        cached_nx = state.last_cache["n_ech_x"]
        cached_backend = state.last_cache.get("backend", "cpp")
        q_val = int(widget.q.value)
        rsf_val = float(widget.render_sigma_factor.value)
        total_ticks = len(cached_results) + 1  # +1 for the phase marker

        @thread_worker(progress={"total": total_ticks, "desc": "Re-rendering"})
        def _run() -> Generator[str | None, None, list[LayerDataTuple]]:
            return (
                yield from rerender(
                    cached_image,
                    cached_results,
                    cached_sigma,
                    cached_ny,
                    cached_nx,
                    q_val,
                    rsf_val,
                    backend=cached_backend,
                )
            )

        def _on_returned(layers: list[LayerDataTuple]) -> None:
            if viewer is None or not layers:
                notifications.show_warning("Re-render produced no layers.")
                return
            # Replace any existing super-res layers tied to this source by
            # name so the new render shows up in the same slot.
            for data, attrs, _ in layers:
                name = attrs["name"]
                if name in viewer.layers:
                    viewer.layers.remove(name)
                viewer.add_image(data, **attrs)
            notifications.show_info("Re-render done.")

        def _on_errored(exc: BaseException) -> None:
            logger.exception("Re-render failed", exc_info=exc)
            notifications.show_error(f"Re-render failed: {exc}")

        def _on_yielded(val: object) -> None:
            if isinstance(val, str) and viewer is not None:
                viewer.status = f"SFW re-render: {val}"

        worker = _run()
        state.active_worker = worker

        def _clear_active() -> None:
            if state.active_worker is worker:
                state.active_worker = None

        worker.returned.connect(_on_returned)
        worker.errored.connect(_on_errored)
        worker.yielded.connect(_on_yielded)
        worker.finished.connect(_clear_active)
        worker.start()

    rerender_btn.clicked.connect(_on_rerender)
    widget.append(rerender_btn)

    if not _CERES_AVAILABLE:
        _disable_choice(widget.backend, "ceres", "ceres (not installed)")


def _disable_choice(combo_widget, value: str, label: str) -> None:
    """Gray out a single item in a magicgui ComboBox so it cannot be picked.

    magicgui exposes a Qt ``QComboBox`` as the native backing widget; flipping
    the underlying ``QStandardItem.setEnabled(False)`` is what Qt uses to
    render the row as greyed-out and skip it on selection. We retain ``value``
    as the item's data role so callers can still match by data even though the
    visible text is the appended "(not installed)" label.
    """
    combo = combo_widget.native
    idx = combo.findData(value)
    if idx == -1:
        idx = combo.findText(value)
    if idx == -1:
        return
    combo.setItemText(idx, label)
    combo.setItemData(idx, value)
    item = combo.model().item(idx)
    if item is not None:
        item.setEnabled(False)


@magic_factory(
    widget_init=_widget_init,
    call_button="Reconstruct",
    n_frames={
        "min": 1,
        "label": "Limit frames",
        "tooltip": (
            "Run on the first N frames only. Leave unset to use the full stack."
        ),
    },
    sigma={
        "min": 1e-4,
        "max": 1.0,
        "step": 1e-4,
        "label": "PSF σ (normalised)",
        "tooltip": (
            "Gaussian PSF standard deviation in normalised [0, 1]² coordinates. "
            "Click 'Estimate σ from image' to fit it from the data."
        ),
    },
    lambda_scale={
        "min": 1e-8,
        "max": 1.0,
        "step": 1e-5,
        "label": "Sparsity (× noise σ)",
        "tooltip": (
            "Regularisation as a multiple of the estimated per-frame noise σ. "
            "Higher = fewer detected spikes. Typical: 1e-4 – 1e-3."
        ),
    },
    max_spikes={
        "min": 1,
        "max": 4096,
        "label": "Max spikes / frame",
        "tooltip": (
            "Hard cap on detected spikes per frame; iteration stops when reached."
        ),
    },
    q={
        "min": 1,
        "max": 32,
        "label": "Super-res factor q",
        "tooltip": "Render the reconstruction on an (N·q × N·q) grid.",
    },
    render_sigma_factor={
        "min": 1.0,
        "max": 32.0,
        "step": 0.5,
        "label": "Render sharpness",
        "tooltip": (
            "Render σ = PSF σ ÷ this. 1 = render at PSF size; 4–8 = STORM-style "
            "point cloud (sharper)."
        ),
    },
    backend={
        "choices": ["cpp", "ceres"],
        "label": "Backend",
        "tooltip": (
            "Optimisation backend. 'cpp' (cppoptlib) is the default fast path; "
            "'ceres' uses the Ceres solver — install the ceres extra if not "
            "available."
        ),
    },
)
def reconstruct_widget(
    image: Image,
    n_frames: int | None = 20,
    sigma: float = 0.0233,
    lambda_scale: float = 1e-4,
    max_spikes: int = 160,
    q: int = 4,
    render_sigma_factor: float = 7.0,
    backend: str = "cpp",
) -> None:
    """Schedule SFW reconstruction in a worker thread.

    The reconstruction runs off the GUI thread so the viewer stays
    responsive. When the worker returns, two Image layers are added to
    the current viewer.
    """
    from napari.qt.threading import thread_worker
    from napari.utils import notifications
    from napari.viewer import current_viewer

    state = _current_widget_state()
    if state is None:
        notifications.show_error("Widget state unavailable; rebuild the widget.")
        return
    widget = _last_widget_ref() if _last_widget_ref is not None else None

    # If a worker is in flight, this click means "Cancel". Stop and return —
    # the user can click again once the form is back in idle state.
    if state.active_worker is not None and getattr(
        state.active_worker, "is_running", False
    ):
        state.active_worker.quit()
        notifications.show_info("Cancelling SFW reconstruction.")
        return

    if image is None:
        notifications.show_error("Select an image layer first.")
        return

    viewer = current_viewer()

    try:
        total_frames = _resolve_total_frames(image, n_frames)
    except ValueError as exc:
        notifications.show_error(f"SFW reconstruction: {exc}")
        return

    chosen_backend = backend
    if chosen_backend == "ceres" and not _CERES_AVAILABLE:
        notifications.show_warning(
            "Ceres backend not installed; falling back to cpp. "
            "Install the system Ceres Solver (e.g. `brew install ceres-solver` "
            "or `apt install libceres-dev`) and reinstall og-smlm to enable it."
        )
        chosen_backend = "cpp"

    # Progress total: 2N + 3 = three phase markers + N bg ticks + N render ticks.
    total_ticks = 2 * total_frames + 3

    @thread_worker(progress={"total": total_ticks, "desc": "SFW reconstruction"})
    def _run() -> Generator[str | None, None, list[LayerDataTuple]]:
        return (
            yield from reconstruct(
                image,
                sigma,
                lambda_scale,
                max_spikes,
                n_frames,
                q,
                render_sigma_factor,
                backend=chosen_backend,
                state=state,
            )
        )

    def _on_returned(layers: list[LayerDataTuple]) -> None:
        if viewer is None:
            notifications.show_warning(
                "Viewer closed during reconstruction; result discarded."
            )
            return
        if not layers:
            notifications.show_warning("SFW reconstruction returned no layers.")
            return
        # Re-running on the same source should replace, not stack — match the
        # Re-render path's remove-then-add semantics.
        for data, attrs, _layer_type in layers:
            name = attrs["name"]
            if name in viewer.layers:
                viewer.layers.remove(name)
            viewer.add_image(data, **attrs)
        notifications.show_info(
            "SFW: per-frame layer added; sum projection added (hidden — "
            "toggle in the layer list)."
        )

    def _on_errored(exc: BaseException) -> None:
        logger.exception("SFW reconstruction failed", exc_info=exc)
        notifications.show_error(f"SFW reconstruction failed: {exc}")

    def _on_yielded(val: object) -> None:
        # Phase markers come through as strings; mirror them to the napari
        # status bar so the user sees what's happening even if the progress
        # bar is offscreen.
        if isinstance(val, str) and viewer is not None:
            viewer.status = f"SFW: {val}"

    worker = _run()
    state.active_worker = worker

    # Flip the call-button label to advertise that a re-click cancels.
    if widget is not None:
        widget.call_button.text = "Cancel"

    def _clear_active() -> None:
        if state.active_worker is worker:
            state.active_worker = None
        if widget is not None:
            widget.call_button.text = "Reconstruct"

    worker.returned.connect(_on_returned)
    worker.errored.connect(_on_errored)
    worker.yielded.connect(_on_yielded)
    worker.finished.connect(_clear_active)
    worker.start()


def _resolve_total_frames(image: Image, n_frames: int | None) -> int:
    """Validate the input image and return the number of frames that will be processed.

    Used by both the widget (to size the progress bar) and ``reconstruct``
    (which re-applies the same slicing on the stack).
    """
    if image.rgb:
        raise ValueError("RGB layers are not supported; provide a grayscale stack.")
    data = image.data
    if data.ndim == 2:
        total = 1
    elif data.ndim == 3:
        total = int(data.shape[0])
    else:
        raise ValueError(f"Expected 2D or 3D grayscale image, got ndim={data.ndim}")
    if n_frames is not None and n_frames < total:
        total = int(n_frames)
    return total


def reconstruct(
    image: Image,
    sigma: float,
    lambda_scale: float,
    max_spikes: int,
    n_frames: int | None,
    q: int,
    render_sigma_factor: float,
    backend: str = "cpp",
    *,
    state: SimpleNamespace | None = None,
) -> Generator[str | None, None, list[LayerDataTuple]]:
    """Pure-compute generator. Yields once per rendered frame; returns layer tuples.

    If ``state`` is provided, the SFW results are stashed on
    ``state.last_cache`` so the widget's Re-render button can skip the
    background-estimation and SFW phases. Tests can construct a bare
    ``SimpleNamespace(last_cache=None)`` to capture the cache without
    instantiating a widget.
    """
    from sfw.background import estimate_background

    _resolve_total_frames(image, n_frames)  # validate up front

    # Slice BEFORE the float32 cast: a 30k-frame uint16 TIFF would otherwise
    # be fully promoted to float32 in memory just to take the first N frames.
    view = np.asarray(image.data)
    if view.ndim == 2:
        sliced = view[None]
    elif n_frames is not None and n_frames < view.shape[0]:
        sliced = view[:n_frames]
    else:
        sliced = view
    stack = sliced.astype(np.float32, copy=False)
    stack = stack / max(stack.max(), 1e-12)

    logger.info(
        "start: stack=%s sigma=%s lambda_scale=%s max_spikes=%s q=%s backend=%s",
        stack.shape,
        sigma,
        lambda_scale,
        max_spikes,
        q,
        backend,
    )

    yield "Estimating background"
    reguls = np.empty(len(stack), dtype=np.float64)
    for i, frame in enumerate(stack):
        bg = estimate_background(frame)
        reguls[i] = lambda_scale * float(bg.noise_std)
        yield  # one tick per frame
    logger.info(
        "reguls: min=%.3e max=%.3e mean=%.3e",
        reguls.min(),
        reguls.max(),
        reguls.mean(),
    )

    if backend == "ceres":
        from sfw import _cpp_sfw_ceres as ext
    else:
        from sfw import _cpp_sfw as ext

    Ny = stack.shape[1]
    Nx = stack.shape[2]
    yield "Running SFW solver"
    results = ext.run_sfw_batch(
        stack.astype(np.float64),
        reguls,
        max_spikes,
        0.0,
        1.0,
        sigma,
        n_threads=0,
    )
    total = sum(int(np.asarray(r.a).size) for r in results)
    logger.info("SFW: %d frames, %d spikes total", len(results), total)

    # Cache for the Re-render button: the user can change q / render_sigma_factor
    # and re-issue just the render path, skipping background+SFW.
    if state is not None:
        state.last_cache = {
            "image": image,
            "results": results,
            "sigma": sigma,
            "n_ech_y": Ny,
            "n_ech_x": Nx,
            "backend": backend,
        }

    yield "Rendering frames"
    layers = yield from _render_to_layers(
        image, results, sigma, Ny, Nx, q, render_sigma_factor, backend=backend
    )
    return layers


def _render_to_layers(
    image: Image,
    results,
    sigma: float,
    Ny: int,
    Nx: int,
    q: int,
    render_sigma_factor: float,
    *,
    backend: str = "cpp",
) -> Generator[None, None, list[LayerDataTuple]]:
    """Render-only path: per-frame Gaussian render + layer-tuple build.

    Yields one None per rendered frame so the napari progress bar advances.
    Returns the per-frame and sum layer tuples ready for ``viewer.add_image``.
    """
    # render_splat_batch is exposed by both extensions over their own
    # (module_local) SFWResult, so dispatch to whichever module produced the
    # results — passing them to the wrong one would TypeError.
    if backend == "ceres":
        from sfw import _cpp_sfw_ceres as render_ext
    else:
        from sfw import _cpp_sfw as render_ext

    N_out_y = Ny * q
    N_out_x = Nx * q
    render_sigma = sigma / render_sigma_factor

    # Single batched C++ call: localised Gaussian splatting, parallelised
    # across frames via std::jthread. Replaces the per-frame scatter+FFT path
    # — cost is O(F · N_atoms · (6σ_px)²) and independent of q.
    super_stack = render_ext.render_splat_batch(
        list(results), N_out_y, N_out_x, 0.0, 1.0, render_sigma, 0, 4.0
    )
    for _ in range(len(results)):
        yield  # preserve the contract of one progress tick per frame

    super_sum = super_stack.sum(axis=0)

    src_data = image.data
    src_scale = np.asarray(image.scale, dtype=float)
    src_translate = np.asarray(image.translate, dtype=float)
    sy, sx = float(src_scale[-2]), float(src_scale[-1])
    ty, tx = float(src_translate[-2]), float(src_translate[-1])
    if src_data.ndim == 3:
        st, tt = float(src_scale[0]), float(src_translate[0])
    else:
        st, tt = 1.0, 0.0

    def _vmax(arr: np.ndarray) -> float | None:
        limit = float(arr.max())
        if limit <= 1e-12:
            return None
        # Splat output has true zeros outside the per-atom window, but background
        # frames (no atoms in the slice) leave whole rows of zeros. Filter low
        # values relative to the maximum so the 99.5th percentile lands on a
        # real splat peak rather than the surrounding zero plateau.
        nz = arr[arr > 1e-5 * limit]
        return float(np.percentile(nz, 99.5)) if nz.size else limit

    def _layer_attrs(name: str, vmax: float | None, **extra) -> dict:
        attrs = {
            "name": name,
            "colormap": "hot",
            "blending": "additive",
            **extra,
        }
        if vmax is not None:
            attrs["contrast_limits"] = (0.0, vmax)
        return attrs

    src_name = image.name or "SFW"
    per_frame_layer = (
        super_stack,
        _layer_attrs(
            f"SFW per-frame — {src_name}",
            _vmax(super_stack),
            scale=(st, sy / q, sx / q),
            translate=(tt, ty, tx),
        ),
        "image",
    )
    accumulated_layer = (
        super_sum,
        _layer_attrs(
            f"SFW sum — {src_name}",
            _vmax(super_sum),
            scale=(sy / q, sx / q),
            translate=(ty, tx),
            visible=False,
        ),
        "image",
    )
    return cast("list[LayerDataTuple]", [per_frame_layer, accumulated_layer])


def rerender(
    image: Image,
    results,
    sigma: float,
    Ny: int,
    Nx: int,
    q: int,
    render_sigma_factor: float,
    *,
    backend: str = "cpp",
) -> Generator[str | None, None, list[LayerDataTuple]]:
    """Render-only generator: re-uses cached SFW results, skips bg + SFW solve."""
    yield "Rendering frames"
    return (
        yield from _render_to_layers(
            image, results, sigma, Ny, Nx, q, render_sigma_factor, backend=backend
        )
    )
