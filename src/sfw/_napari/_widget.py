"""napari widget for the OG-SMLM plugin.

Takes an Image layer (a frame or a stack) and renders Image layers:

- "SFW per-frame — <source>": one super-resolved image per frame;
- "SFW sum — <source>": their sum, available on demand.

Solving and rendering run in a napari ``thread_worker`` so the viewer stays
responsive. They are plain generators (:func:`reconstruct`, :func:`rerender`)
that yield once per solved frame and at each phase to drive the progress bar;
frames are solved in batches through :mod:`sfw.pipeline`, so a cancel takes
effect at the next batch boundary.
"""

import functools
import logging
from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
from magicgui.widgets import FunctionGui, Label, PushButton
from napari.layers import Image
from napari.types import LayerDataTuple
from napari.utils import notifications

from sfw import render
from sfw._backends import ceres_available
from sfw.pipeline import DEFAULT_LAMBDA_SCALE, iter_reconstruct_stack
from sfw.psf import GaussianPSF
from sfw.result import Reconstruction
from sfw.solver import DEFAULT_MAX_ITER, Backend

logger = logging.getLogger(__name__)

_CERES_AVAILABLE = ceres_available()

RenderProgress = Generator[str | None, None, list[LayerDataTuple]]


# ── Pure compute (no Qt): solve and render as progress generators ────────────


def _resolve_total_frames(image: Image, n_frames: int | None) -> int:
    """Validate ``image`` and return how many frames will be processed."""
    if image.rgb:
        raise ValueError("RGB layers are not supported; provide a grayscale stack.")
    ndim = image.data[0].ndim if image.multiscale else image.data.ndim
    if ndim == 2:
        return 1
    if ndim != 3:
        raise ValueError(f"Expected 2D or 3D grayscale image, got ndim={ndim}")
    total = int(image.data.shape[0])
    return total if n_frames is None else min(total, int(n_frames))


def _selected_frames(image: Image, n_frames: int | None) -> np.ndarray:
    """The frames to solve, as an array.

    Slices the layer's own array before ``np.asarray`` (a lazy, e.g. dask,
    layer would otherwise load every frame), and solves a multiscale layer on
    its full-resolution level.
    """
    data = cast("np.ndarray", image.data[0] if image.multiscale else image.data)
    if data.ndim == 2:
        return np.asarray(data)[None]
    if n_frames is not None and n_frames < data.shape[0]:
        return np.asarray(data[:n_frames])
    return np.asarray(data)


def reconstruct(
    image: Image,
    sigma_px: float,
    lambda_scale: float,
    max_iter: int,
    n_frames: int | None,
    q: int,
    render_sigma_factor: float,
    backend: str = "cpp",
    *,
    on_solved: Callable[[list[Reconstruction]], None] | None = None,
    include_sum: bool = True,
) -> RenderProgress:
    """Solve and render ``image``; yields progress, returns layer tuples.

    ``on_solved`` receives the per-frame results before rendering starts, so
    the caller can cache them for :func:`rerender`.
    """
    _resolve_total_frames(image, n_frames)  # validate up front
    stack = _selected_frames(image, n_frames)
    logger.info(
        "start: stack=%s sigma_px=%s lambda_scale=%s max_iter=%s q=%s backend=%s",
        stack.shape,
        sigma_px,
        lambda_scale,
        max_iter,
        q,
        backend,
    )

    yield "Running SFW solver"
    results: list[Reconstruction] = []
    for batch in iter_reconstruct_stack(
        stack,
        GaussianPSF(sigma_px),
        lambda_scale=lambda_scale,
        max_iter=max_iter,
        backend=cast("Backend", backend),
    ):
        results.extend(batch.results)
        for _ in batch.results:
            yield  # one tick per solved frame

    capped = sum(not r.converged for r in results)
    logger.info(
        "SFW: %d frames, %d spikes total",
        len(results),
        sum(r.n_spikes for r in results),
    )
    if capped:
        logger.warning(
            "%d/%d frames reached the iteration cap and are not converged",
            capped,
            len(results),
        )
    if on_solved is not None:
        on_solved(results)

    return (
        yield from rerender(
            image, results, sigma_px, q, render_sigma_factor, include_sum=include_sum
        )
    )


def rerender(
    image: Image,
    results: list[Reconstruction],
    sigma_px: float,
    q: int,
    render_sigma_factor: float,
    *,
    include_sum: bool = True,
) -> RenderProgress:
    """Render already-solved ``results``; yields progress, returns layer tuples.

    Splats have width ``sigma_px / render_sigma_factor`` source pixels.
    """
    yield "Rendering frames"
    per_frame = render.splat(
        results, sigma_px=sigma_px / render_sigma_factor, upsample=q
    )
    return _layers(
        image,
        per_frame,
        render.upsampled_pixel_size(results[0].shape, q),
        include_sum=include_sum,
    )


def _contrast_max(arr: np.ndarray) -> float | None:
    """A display maximum that lands on splat peaks, not the empty background."""
    limit = float(arr.max())
    if limit <= 1e-12:
        return None
    # Splats leave true zeros between atoms; ignore near-zero values so the
    # 99.5th percentile is taken over the splats themselves.
    # Bound the mask and percentile workspace for large rendered stacks.
    flat = arr.reshape(-1)
    sample_budget = 1_000_000
    stride = (flat.size + sample_budget - 1) // sample_budget
    sample = flat[::stride]
    nz = sample[sample > 1e-5 * limit]
    return float(np.percentile(nz, 99.5)) if nz.size else limit


def _layers(
    image: Image,
    per_frame: np.ndarray,
    pixel_size: tuple[float, float],
    *,
    include_sum: bool = True,
) -> list[LayerDataTuple]:
    """Layer tuples placing the renders over ``image`` in world coordinates."""
    # Map the render grid into source pixels, then apply the full source
    # transform. The sum uses the spatial coordinates of source frame zero.
    origin = np.asarray(image.data_to_world(np.zeros(image.ndim)))
    basis = np.eye(image.ndim)
    linear = np.column_stack(
        [np.asarray(image.data_to_world(axis)) - origin for axis in basis]
    )
    linear[:, -2:] *= pixel_size
    frames_affine = np.eye(4)
    start = 3 - image.ndim
    frames_affine[start:3, start:3] = linear
    frames_affine[start:3, 3] = origin
    frames = _image_layer(f"SFW per-frame — {image.name}", per_frame, frames_affine)
    return [frames, _sum_layer(image, frames)] if include_sum else [frames]


def _image_layer(name, data, affine, **extra) -> LayerDataTuple:
    attrs = {
        "name": name,
        "colormap": "gray",
        "blending": "additive",
        "affine": affine,
        **extra,
    }
    attrs["contrast_limits"] = (0.0, _contrast_max(data) or 1.0)
    return LayerDataTuple((data, attrs, "image"))


def _sum_layer(image: Image, frames: LayerDataTuple) -> LayerDataTuple:
    data, attrs, _ = frames
    return _image_layer(
        f"SFW sum — {image.name}",
        np.asarray(data).sum(axis=0),
        attrs["affine"][1:, 1:].copy(),
        visible=False,
    )


# ── The widget ───────────────────────────────────────────────────────────────

_PARAM_OPTIONS = {
    "n_frames": {
        "min": 1,
        "label": "Limit frames",
        "tooltip": "Run on the first N frames only. Leave unset for the full stack.",
    },
    "sigma_px": {
        "min": 0.1,
        "max": 50.0,
        "step": 0.05,
        "label": "PSF σ (px)",
        "tooltip": (
            "Gaussian PSF standard deviation in source pixels. Click "
            "'Estimate σ from image' to fit it from the data."
        ),
    },
    "lambda_scale": {
        "min": 1e-2,
        "max": 100.0,
        "step": 0.1,
        "label": "Sparsity (× noise σ)",
        "tooltip": (
            "Regularisation as a multiple of each frame's noise level, "
            "adjusted for the PSF width. Higher = "
            "fewer false detections, lower = more dim molecules. Click "
            "'Estimate λ from image' to calibrate automatically."
        ),
    },
    "max_iter": {
        "min": 1,
        "max": 4096,
        "label": "Max iterations / frame",
        "tooltip": (
            "Cap on SFW iterations, and so on molecules, per frame. Frames "
            "reaching it are reported as not converged."
        ),
    },
    "q": {
        "min": 1,
        "max": 32,
        "label": "Super-res factor q",
        "tooltip": "Render on a grid q times finer along each axis.",
    },
    "render_sigma_factor": {
        "min": 1.0,
        "max": 32.0,
        "step": 0.5,
        "label": "Render sharpness",
        "tooltip": (
            "Render σ = PSF σ ÷ this. 1 = render at PSF size; 4–8 = STORM-style "
            "point cloud (sharper)."
        ),
    },
    "backend": {
        "choices": ["cpp", "ceres"],
        "label": "Backend",
        "tooltip": (
            "Optimisation backend. 'cpp' (cppoptlib) is the default fast path; "
            "'ceres' needs the Ceres solver at build time."
        ),
    },
}


@dataclass
class _SolvedCache:
    """Results of the latest Reconstruct, for Re-render."""

    image: Image
    results: list[Reconstruction]
    sigma_px: float


def _resolve_backend(backend: str) -> Backend:
    """``backend``, or cpp when ceres was requested but is not installed."""
    if backend == "ceres" and not _CERES_AVAILABLE:
        return "cpp"
    return cast("Backend", backend)


def _when_idle(message: str) -> Callable[[Callable[..., None]], Callable[..., None]]:
    """Run the decorated widget action only when no job is running."""

    def decorate(action: Callable[..., None]) -> Callable[..., None]:
        @functools.wraps(action)
        def guarded(self: "ReconstructWidget", *args: object, **kwargs: object) -> None:
            if self.busy:
                notifications.show_warning(message)
                return
            action(self, *args, **kwargs)

        return guarded

    return decorate


class ReconstructWidget(FunctionGui):
    """Form + Reconstruct / Preview / Re-render buttons; owns its run state."""

    def __init__(self) -> None:
        super().__init__(
            self._reconstruct,
            call_button="Reconstruct",
            param_options=_PARAM_OPTIONS,
        )
        self._worker = None
        self._cancellable = False
        self._cache: _SolvedCache | None = None
        self._outputs: dict[tuple[Image, str], Image] = {}
        self._latest_render: tuple[Image, LayerDataTuple] | None = None

        # Section headers — inserted bottom-up so each index stays valid.
        self.insert(self.index("q"), Label(value="── Render ──"))
        self.insert(self.index("sigma_px"), Label(value="── Optimization ──"))
        self.insert(self.index("n_frames"), Label(value="── Workflow ──"))

        self._add_button(
            "Estimate σ from image", self._estimate_sigma, after="sigma_px"
        )
        self._add_button(
            "Estimate λ from image", self._estimate_lambda, after="lambda_scale"
        )
        self._add_button("Preview (first frame)", self._preview)
        self._add_button("Re-render (latest results)", self._rerender)
        self._add_button("Show sum", self._show_sum)

        if not _CERES_AVAILABLE:
            _disable_choice(self["backend"], "ceres", "ceres (not installed)")

    def _add_button(
        self, text: str, action: Callable[[], None], *, after: str | None = None
    ) -> None:
        button = PushButton(text=text)
        button.clicked.connect(action)
        if after is None:
            self.append(button)
        else:
            self.insert(self.index(after) + 1, button)

    # ── run plumbing ─────────────────────────────────────────────────────────

    @property
    def busy(self) -> bool:
        # Cleared by the worker's ``finished`` signal. ``is_running`` is not used:
        # it is still False between ``start()`` and the thread picking it up.
        return self._worker is not None

    def _start(
        self,
        job: Callable[[], object],
        *,
        desc: str,
        on_returned: Callable[[Any], None],
        total: int | None = None,
        cancellable: bool = False,
    ) -> None:
        """Run ``job`` in a thread worker and hand its result to ``on_returned``.

        With ``total``, ``job`` returns a progress generator: each value it
        yields ticks the progress bar, and strings are shown in the status bar.
        """
        from napari.qt.threading import thread_worker
        from napari.viewer import current_viewer

        viewer = current_viewer()
        if total is None:
            worker = thread_worker(job, progress={"desc": desc})()
        else:

            def run() -> RenderProgress:
                # thread_worker only reports progress for a generator function.
                return (yield from cast("RenderProgress", job()))

            worker = thread_worker(run, progress={"total": total, "desc": desc})()

            def on_yielded(val: object) -> None:
                if isinstance(val, str) and viewer is not None:
                    viewer.status = f"{desc}: {val}"

            worker.yielded.connect(on_yielded)

        def on_errored(exc: BaseException) -> None:
            logger.error("%s failed", desc, exc_info=exc)
            notifications.show_error(f"{desc} failed: {exc}")

        def on_finished() -> None:
            if self._worker is worker:
                self._worker = None
                self._cancellable = False
            self._set_call_label("Reconstruct")

        self._worker = worker
        self._cancellable = cancellable
        if cancellable:
            self._set_call_label("Cancel")  # a re-click cancels
        worker.returned.connect(on_returned)
        worker.errored.connect(on_errored)
        worker.finished.connect(on_finished)
        worker.start()

    def _publisher(
        self,
        source: Image,
        kinds: Sequence[str],
        done_message: str,
        on_published: Callable[[], None] | None = None,
    ) -> Callable[[list[LayerDataTuple]], None]:
        """Callback adding (or updating in place) one layer per ``kinds`` entry.

        A full render (``kinds`` starting with ``"frames"``) also drops a sum
        layer it no longer produces, and becomes the latest render.
        """
        from napari.viewer import current_viewer

        viewer = current_viewer()
        full_render = kinds[0] == "frames"

        def publish(layers: list[LayerDataTuple]) -> None:
            if viewer is None:
                notifications.show_warning("Viewer closed; result discarded.")
                return
            for kind, (data, attrs, _) in zip(kinds, layers, strict=False):
                layer = self._outputs.get((source, kind))
                if layer is None or layer not in viewer.layers:
                    layer = cast("Image", viewer.add_image(data, **attrs))
                    self._outputs[(source, kind)] = layer
                else:
                    layer.affine = attrs["affine"]
                    layer.data = data
                    layer.contrast_limits_range = attrs["contrast_limits"]
                    layer.contrast_limits = attrs["contrast_limits"]
                if not full_render:
                    layer.visible = True
            if full_render:
                if len(layers) == 1:
                    stale = self._outputs.pop((source, "sum"), None)
                    if stale is not None and stale in viewer.layers:
                        viewer.layers.remove(stale)
                self._latest_render = (source, layers[0])
            if on_published is not None:
                on_published()
            notifications.show_info(done_message)

        return publish

    def _set_call_label(self, text: str) -> None:
        if self.call_button is not None:
            self.call_button.text = text

    # ── actions ──────────────────────────────────────────────────────────────

    def _reconstruct(
        self,
        image: Image,
        n_frames: int | None = 20,
        sigma_px: float = 1.5,
        lambda_scale: float = DEFAULT_LAMBDA_SCALE,
        max_iter: int = DEFAULT_MAX_ITER,
        q: int = 4,
        render_sigma_factor: float = 7.0,
        backend: str = "cpp",
    ) -> None:
        """Reconstruct the selected layer, or cancel the run in progress."""
        if self.busy:
            if self._cancellable and self._worker is not None:
                self._worker.quit()
                notifications.show_info("Cancelling SFW reconstruction.")
            else:
                notifications.show_warning("Wait for the current SFW job to finish.")
            return
        if image is None:
            notifications.show_error("Select an image layer first.")
            return
        try:
            total = _resolve_total_frames(image, n_frames)
        except ValueError as exc:
            notifications.show_error(f"SFW reconstruction: {exc}")
            return
        if _resolve_backend(backend) != backend:
            notifications.show_warning(
                "Ceres backend not installed; falling back to cpp. Install the "
                "Ceres Solver (e.g. `brew install ceres-solver` or `apt install "
                "libceres-dev`) and reinstall og-smlm to enable it."
            )

        solved: list[Reconstruction] = []

        def publish_cache() -> None:
            self._cache = _SolvedCache(image, solved, sigma_px)

        include_sum = self._sum_visible(image)
        self._start(
            lambda: reconstruct(
                image,
                sigma_px,
                lambda_scale,
                max_iter,
                n_frames,
                q,
                render_sigma_factor,
                _resolve_backend(backend),
                on_solved=solved.extend,
                include_sum=include_sum,
            ),
            total=total + 2,
            desc="SFW reconstruction",
            on_returned=self._publisher(
                image,
                ("frames", "sum"),
                "SFW reconstruction ready.",
                on_published=publish_cache,
            ),
            cancellable=True,
        )

    @_when_idle("A reconstruction is already in progress.")
    def _rerender(self) -> None:
        if self._cache is None:
            notifications.show_warning(
                "No reconstruction yet. Click Reconstruct first."
            )
            return
        cache = self._cache
        q = int(self["q"].value)
        factor = float(self["render_sigma_factor"].value)
        include_sum = self._sum_visible(cache.image)
        self._start(
            lambda: rerender(
                cache.image,
                cache.results,
                cache.sigma_px,
                q,
                factor,
                include_sum=include_sum,
            ),
            total=1,
            desc="SFW re-render",
            on_returned=self._publisher(
                cache.image, ("frames", "sum"), "Re-render done."
            ),
        )

    def _sum_visible(self, source: Image) -> bool:
        from napari.viewer import current_viewer

        viewer = current_viewer()
        layer = self._outputs.get((source, "sum"))
        return (
            viewer is not None
            and layer is not None
            and layer in viewer.layers
            and layer.visible
        )

    @_when_idle("Wait for the current SFW job to finish.")
    def _show_sum(self) -> None:
        from napari.viewer import current_viewer

        if self._latest_render is None:
            notifications.show_warning("Run a reconstruction first.")
            return
        source, frames = self._latest_render
        viewer = current_viewer()
        layer = self._outputs.get((source, "sum"))
        if viewer is not None and layer is not None and layer in viewer.layers:
            layer.visible = True
            return

        def project() -> RenderProgress:
            yield "Computing sum"
            return [_sum_layer(source, frames)]

        self._start(
            project,
            total=1,
            desc="SFW sum",
            on_returned=self._publisher(source, ("sum",), "SFW sum ready."),
        )

    @_when_idle("A reconstruction is already in progress.")
    def _preview(self) -> None:
        n_frames = self["n_frames"]
        saved = n_frames.value
        n_frames.value = 1
        try:
            self()
        finally:
            n_frames.value = saved

    def _sample_frames(self, what: str) -> np.ndarray | None:
        """Up to 10 frames of the selected layer, or None after notifying why."""
        image = self["image"].value
        if image is None:
            notifications.show_warning("Select an image layer first.")
            return None
        try:
            return _selected_frames(image, 10).astype(np.float64)
        except ValueError as exc:
            notifications.show_error(f"Cannot estimate {what}: {exc}")
            return None

    def _estimate_sigma(self) -> None:
        from sfw.psf import estimate_psf_sigma

        frames = self._sample_frames("σ")
        if frames is None:
            return
        sigma_px = estimate_psf_sigma(frames)
        if sigma_px is None:
            notifications.show_warning("Could not estimate σ: no isolated spots found.")
            return
        self["sigma_px"].value = sigma_px
        notifications.show_info(f"Estimated PSF σ ≈ {sigma_px:.2f} px")

    @_when_idle("A reconstruction is already in progress.")
    def _estimate_lambda(self) -> None:
        from sfw.regularization import estimate_lambda_scale

        frames = self._sample_frames("λ")
        if frames is None:
            return
        psf = GaussianPSF(float(self["sigma_px"].value))
        backend = _resolve_backend(str(self["backend"].value))

        def show(value: float) -> None:
            scale = float(np.clip(value, 1e-2, 100.0))
            self["lambda_scale"].value = scale
            notifications.show_info(f"Estimated λ scale ≈ {scale:.2f} × noise σ")

        self._start(
            lambda: estimate_lambda_scale(frames, psf, backend=backend),
            desc="SFW λ estimation",
            on_returned=show,
        )


def _disable_choice(combo_widget, value: str, label: str) -> None:
    """Grey out one item of a magicgui ComboBox so it cannot be picked.

    Relabels the Qt ``QComboBox`` row and disables its ``QStandardItem``; the
    item keeps ``value`` as its data so callers can still match it.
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


# The napari manifest's widget contribution.
reconstruct_widget = ReconstructWidget
