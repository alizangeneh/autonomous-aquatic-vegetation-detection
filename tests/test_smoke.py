"""
Smoke tests.

These tests are intentionally minimal.
Their purpose is to verify that:
- the project imports correctly
- core modules can be discovered by Python
- no critical import-time errors exist

They are NOT intended to test model accuracy or training quality.
"""


def test_imports():
    """
    Basic import test to ensure the package structure is valid.
    """
    import src  # noqa: F401
    import src.config  # noqa: F401
    import src.data  # noqa: F401
    import src.sensors  # noqa: F401
    import src.models  # noqa: F401
    import src.training  # noqa: F401
    import src.evaluation  # noqa: F401
    import src.utils  # noqa: F401


def test_numpy_available():
    """
    Ensure numpy is available, as it is a hard dependency.
    """
    import numpy as np

    x = np.array([1, 2, 3])
    assert x.sum() == 6


def test_project_root_resolution():
    """
    Check that project root resolution works and returns a directory.
    """
    from src.utils.io import project_root

    root = project_root()
    assert root.exists()
    assert root.is_dir()
