"""The Python snippets in README.md run as written.

Every ```python block is executed in order in one namespace, seeded with small
synthetic data under the names the README uses. A block preceded by a
``<!-- readme-test: skip -->`` line (one that needs files or optional extras)
is skipped.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
from _helpers import make_synth_frame, pedestal_stack

README = Path(__file__).resolve().parent.parent / "README.md"
_BLOCK = re.compile(
    r"(?P<skip><!-- readme-test: skip -->\n)?```python\n(?P<code>.*?)```", re.DOTALL
)


def _blocks() -> list[tuple[int, str, bool]]:
    text = README.read_text(encoding="utf-8")
    return [
        (text.count("\n", 0, m.start("code")) + 1, m["code"], bool(m["skip"]))
        for m in _BLOCK.finditer(text)
    ]


def _namespace() -> dict:
    stack = pedestal_stack(n_frames=3)
    ny, nx = stack.shape[1:]
    clean = make_synth_frame(
        [[0.3, 0.4], [0.6, 0.7]], [1.0, 0.8], sigma=0.03, dtype=np.float64
    )
    yy, xx = np.mgrid[-7:8, -7:8]
    return {
        "np": np,
        "stack": stack,
        "frame": stack[0],
        "acquisition": clean,
        "image": clean,
        "psf_stamp": np.exp(-(yy**2 + xx**2) / (2 * 1.9**2)),
        "Ny": ny,
        "Nx": nx,
    }


def test_readme_has_python_blocks():
    assert sum(not skip for _, _, skip in _blocks()) >= 5


def test_readme_python_blocks_run():
    ns = _namespace()
    for line, code, skip in _blocks():
        if skip:
            continue
        with warnings.catch_warnings():
            # check_sigma warns by design when the assumed width is off.
            warnings.simplefilter("ignore", UserWarning)
            # Running the project's own README is the point of this test; the
            # filename makes a traceback name the failing block's line.
            exec(compile(code, f"README.md:{line}", "exec"), ns)  # noqa: S102
