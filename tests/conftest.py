"""
Pytest configuration shared across the test suite.

Sets XLA_FLAGS *before* any test module imports JAX, so that
jax.devices("cpu") returns N virtual devices for make_sfw_parallel tests.

Also sets KMP_DUPLICATE_LIB_OK so the Ceres-linked C++ extension can be
imported on macOS without OpenMP runtime conflicts (Ceres pulls in libomp
which collides with the one already loaded by torch/numpy).
"""

import os

# Must be set before `import jax` is executed anywhere in the process.
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=2")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
