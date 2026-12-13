import pytest


@pytest.fixture
def mac():
    """Public API of the INSTALLED package (never imported from sources)."""
    from tensor_ops import mac as _mac

    return _mac
