"""Open napari with the EPFL SMLM real-data stack and the SFW widget docked.

Adjust the parameters in the widget panel (sigma, lambda scale, max spikes,
n_frames) then click "Reconstruct" — two Image layers (a per-frame
super-resolved stack and a sum projection) will be added over the stack.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Must precede any import that pulls libomp (numpy / scipy, or Ceres via the
# C++ extension): libomp reads this env var at load time, so setting it later
# is a no-op.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import napari  # noqa: E402
import tifffile  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
STACK_PATH = REPO_ROOT / "data_smlm" / "real_data_smlm.tif"


def main() -> int:
    if not STACK_PATH.exists():
        print(f"ERROR: stack not found: {STACK_PATH}", file=sys.stderr)
        return 1

    stack = tifffile.imread(str(STACK_PATH))
    print(f"[+] Loaded {STACK_PATH.name}  shape={stack.shape}  dtype={stack.dtype}")

    viewer = napari.Viewer()
    viewer.add_image(stack, name="SMLM stack", colormap="gray", contrast_limits=None)
    viewer.window.add_plugin_dock_widget("og-smlm", widget_name="SFW Reconstruction")

    napari.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
