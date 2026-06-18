"""napari plugin entry point for OG-SMLM.

The manifest (napari.yaml) is loaded by napari at startup and points at
``sfw._napari._widget.reconstruct_widget``. Computation lives in
``sfw._cpp_sfw`` (via ``sfw.create_runner``); this package only wires it into
napari.
"""
