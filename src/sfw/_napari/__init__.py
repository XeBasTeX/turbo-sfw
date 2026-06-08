"""napari plugin entry point for OG-SMLM.

The manifest (napari.yaml) is loaded by napari at startup and points at
``sfw._napari._widget.reconstruct_widget``. Computation lives in
``sfw.runners`` / ``sfw._cpp_sfw``; this package only wires it into napari.
"""
