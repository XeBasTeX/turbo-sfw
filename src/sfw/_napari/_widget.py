"""napari widget for the OG-SMLM plugin.

Takes an Image layer (a frame or a stack) and adds two Image layers:

- "SFW per-frame — <source>": one super-resolved image per frame;
- "SFW sum — <source>": their sum, hidden by default.

Solving and rendering run in a napari ``thread_worker`` so the viewer stays
responsive. They are plain generators (:func:`reconstruct`, :func:`rerender`)
that yield once per solved and per rendered frame to drive the progress bar;
frames are solved in batches through :mod:`sfw.pipeline`, so a cancel takes
effect at the next batch boundary.
"""

import logging
from collections.abc import Callable, Generator
from dataclasses import dataclass
from typing import cast

import numpy as np
from magicgui.widgets import FunctionGui, Label, PushButton
from napari.layers import Image
from napari.types import LayerDataTuple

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

    return (yield from rerender(image, results, sigma_px, q, render_sigma_factor))


def rerender(
    image: Image,
    results: list[Reconstruction],
    sigma_px: float,
    q: int,
    render_sigma_factor: float,
) -> RenderProgress:
    """Render already-solved ``results``; yields progress, returns layer tuples.

    Splats have width ``sigma_px / render_sigma_factor`` source pixels.
    """
    yield "Rendering frames"
    per_frame = render.splat(
        results, sigma_px=sigma_px / render_sigma_factor, upsample=q
    )
    for _ in results:
        yield  # one tick per rendered frame
    return _layers(image, per_frame, render.upsampled_pixel_size(results[0].shape, q))


def _contrast_max(arr: np.ndarray) -> float | None:
    """A display maximum that lands on splat peaks, not the empty background."""
    limit = float(arr.max())
    if limit <= 1e-12:
        return None
    # Splats leave true zeros between atoms; ignore near-zero values so the
    # 99.5th percentile is taken over the splats themselves.
    nz = arr[arr > 1e-5 * limit]
    return float(np.percentile(nz, 99.5)) if nz.size else limit


def _layers(
    image: Image, per_frame: np.ndarray, pixel_size: tuple[float, float]
) -> list[LayerDataTuple]:
    """Layer tuples placing the renders over ``image`` in world coordinates."""
    scale = np.asarray(image.scale, dtype=float)
    translate = np.asarray(image.translate, dtype=float)
    sy, sx = float(scale[-2]) * pixel_size[0], float(scale[-1]) * pixel_size[1]
    ty, tx = float(translate[-2]), float(translate[-1])
    if image.ndim == 3:
        st, tt = float(scale[0]), float(translate[0])
    else:
        st, tt = 1.0, 0.0

    def attrs(name: str, data: np.ndarray, **extra) -> dict:
        out = {"name": name, "colormap": "hot", "blending": "additive", **extra}
        vmax = _contrast_max(data)
        if vmax is not None:
            out["contrast_limits"] = (0.0, vmax)
        return out

    src = image.name or "SFW"
    total = per_frame.sum(axis=0)
    # LayerDataTuple is a NewType over tuple.
    frames_layer = LayerDataTuple(
        (
            per_frame,
            attrs(
                f"SFW per-frame — {src}",
                per_frame,
                scale=(st, sy, sx),
                translate=(tt, ty, tx),
            ),
            "image",
        )
    )
    sum_layer = LayerDataTuple(
        (
            total,
            attrs(
                f"SFW sum — {src}",
                total,
                scale=(sy, sx),
                translate=(ty, tx),
                visible=False,
            ),
            "image",
        )
    )
    return [frames_layer, sum_layer]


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
            "Regularisation as a multiple of each frame's noise level. Higher = "
            "fewer false detections, lower = more dim molecules. Typical: 2 – 5."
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


class ReconstructWidget(FunctionGui):
    """Form + Reconstruct / Preview / Re-render buttons; owns its run state."""

    def __init__(self) -> None:
        super().__init__(
            self._reconstruct,
            call_button="Reconstruct",
            param_options=_PARAM_OPTIONS,
        )
        self._worker = None
        self._cache: _SolvedCache | None = None

        # Section headers — inserted bottom-up so each index stays valid.
        self.insert(self.index("q"), Label(value="── Render ──"))
        self.insert(self.index("sigma_px"), Label(value="── Optimization ──"))
        self.insert(self.index("n_frames"), Label(value="── Workflow ──"))

        estimate = PushButton(text="Estimate σ from image")
        estimate.clicked.connect(self._estimate_sigma)
        self.insert(self.index("sigma_px") + 1, estimate)

        preview = PushButton(text="Preview (first frame)")
        preview.clicked.connect(self._preview)
        self.append(preview)

        rerender_btn = PushButton(text="Re-render (latest results)")
        rerender_btn.clicked.connect(self._rerender)
        self.append(rerender_btn)

        if not _CERES_AVAILABLE:
            _disable_choice(self["backend"], "ceres", "ceres (not installed)")

    # ── run plumbing ─────────────────────────────────────────────────────────

    @property
    def busy(self) -> bool:
        return self._worker is not None and getattr(self._worker, "is_running", False)

    def _start(
        self,
        job: Callable[[], RenderProgress],
        *,
        total: int,
        desc: str,
        done_message: str,
        cancellable: bool = False,
    ) -> None:
        """Run ``job`` in a thread worker and add the layers it returns."""
        from napari.qt.threading import thread_worker
        from napari.utils import notifications
        from napari.viewer import current_viewer

        viewer = current_viewer()

        def on_returned(layers: list[LayerDataTuple]) -> None:
            if viewer is None:
                notifications.show_warning("Viewer closed; result discarded.")
                return
            # Re-running on the same source replaces its layers.
            for data, attrs, _ in layers:
                if attrs["name"] in viewer.layers:
                    viewer.layers.remove(attrs["name"])
                viewer.add_image(data, **attrs)
            notifications.show_info(done_message)

        def on_errored(exc: BaseException) -> None:
            logger.exception("%s failed", desc, exc_info=exc)
            notifications.show_error(f"{desc} failed: {exc}")

        def on_yielded(val: object) -> None:
            # Phase markers are strings; mirror them to the status bar.
            if isinstance(val, str) and viewer is not None:
                viewer.status = f"{desc}: {val}"

        def run() -> RenderProgress:
            # thread_worker only yields progress for a generator function.
            return (yield from job())

        worker = thread_worker(run, progress={"total": total, "desc": desc})()
        self._worker = worker
        if cancellable:
            self._set_call_label("Cancel")  # a re-click cancels

        def on_finished() -> None:
            if self._worker is worker:
                self._worker = None
            self._set_call_label("Reconstruct")

        worker.returned.connect(on_returned)
        worker.errored.connect(on_errored)
        worker.yielded.connect(on_yielded)
        worker.finished.connect(on_finished)
        worker.start()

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
        from napari.utils import notifications

        worker = self._worker
        if worker is not None and self.busy:
            worker.quit()
            notifications.show_info("Cancelling SFW reconstruction.")
            return
        if image is None:
            notifications.show_error("Select an image layer first.")
            return
        try:
            total = _resolve_total_frames(image, n_frames)
        except ValueError as exc:
            notifications.show_error(f"SFW reconstruction: {exc}")
            return
        if backend == "ceres" and not _CERES_AVAILABLE:
            notifications.show_warning(
                "Ceres backend not installed; falling back to cpp. Install the "
                "Ceres Solver (e.g. `brew install ceres-solver` or `apt install "
                "libceres-dev`) and reinstall og-smlm to enable it."
            )
            backend = "cpp"

        def remember(results: list[Reconstruction]) -> None:
            self._cache = _SolvedCache(image, results, sigma_px)

        self._start(
            lambda: reconstruct(
                image,
                sigma_px,
                lambda_scale,
                max_iter,
                n_frames,
                q,
                render_sigma_factor,
                backend,
                on_solved=remember,
            ),
            total=2 * total + 2,  # two phase markers + solve and render ticks
            desc="SFW reconstruction",
            done_message="SFW: per-frame layer added; sum layer added (hidden).",
            cancellable=True,
        )

    def _rerender(self) -> None:
        from napari.utils import notifications

        if self._cache is None:
            notifications.show_warning(
                "No reconstruction yet. Click Reconstruct first."
            )
            return
        if self.busy:
            notifications.show_warning("A reconstruction is already in progress.")
            return
        cache = self._cache
        q = int(self["q"].value)
        factor = float(self["render_sigma_factor"].value)
        self._start(
            lambda: rerender(cache.image, cache.results, cache.sigma_px, q, factor),
            total=len(cache.results) + 1,
            desc="SFW re-render",
            done_message="Re-render done.",
        )

    def _preview(self) -> None:
        from napari.utils import notifications

        if self.busy:
            notifications.show_warning("A reconstruction is already in progress.")
            return
        n_frames = self["n_frames"]
        saved = n_frames.value
        n_frames.value = 1
        try:
            self()
        finally:
            n_frames.value = saved

    def _estimate_sigma(self) -> None:
        from napari.utils import notifications

        from sfw.psf import estimate_psf_sigma

        image = self["image"].value
        if image is None:
            notifications.show_warning("Select an image layer first.")
            return
        try:
            frames = _selected_frames(image, 10).astype(np.float64)
        except ValueError as exc:
            notifications.show_error(f"Cannot estimate σ: {exc}")
            return
        sigma_px = estimate_psf_sigma(frames)
        if sigma_px is None:
            notifications.show_warning("Could not estimate σ: no isolated spots found.")
            return
        self["sigma_px"].value = sigma_px
        notifications.show_info(f"Estimated PSF σ ≈ {sigma_px:.2f} px")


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
