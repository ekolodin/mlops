import numpy as np
import pytest


def test_same_object_as_all_inputs(mac):
    """Один и тот же ndarray передан на все три позиции — считаем a*a+a."""
    a = np.arange(24.0).reshape(2, 3, 4)
    np.testing.assert_allclose(mac(a, a, a), a * a + a, rtol=1e-12, atol=1e-12)


def test_four_dim_input_rejected(mac):
    """Негативный: 4D-массив, хотя dtype/layout корректны."""
    x = np.zeros((1, 2, 3, 4), dtype=np.float64)
    with pytest.raises(ValueError):
        mac(x, x, x)


def test_fortran_order_rejected(mac):
    """Граничный по памяти: F-order, но float64 и 3D."""
    a = np.asfortranarray(np.arange(24.0).reshape(2, 3, 4))
    b = np.ones((2, 3, 4), dtype=np.float64)
    c = np.zeros((2, 3, 4), dtype=np.float64)
    assert not a.flags.c_contiguous
    with pytest.raises(ValueError):
        mac(a, b, c)