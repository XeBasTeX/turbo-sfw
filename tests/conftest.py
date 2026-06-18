"""
Pytest configuration shared across the test suite.

Sets KMP_DUPLICATE_LIB_OK so the Ceres-linked C++ extension can be imported on
macOS without OpenMP runtime conflicts (Ceres pulls in a libomp via
libopenblas/libcholmod which collides with the one already loaded by numpy).
"""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
