import numpy as np
import pytest

from tensor_ops import mac


def test_mac_accepts_equivalent_float64_dtype_objects():
    dtype = np.dtype("float64", copy=True)
    a = np.array([[[2.0], [-4.0]], [[0.5], [0.0]]], dtype=dtype)
    b = np.array([[[3.0], [0.5]], [[-2.0], [7.0]]], dtype=dtype)
    c = np.array([[[-1.0], [2.0]], [[0.25], [-3.0]]], dtype=dtype)
    expected = np.array([[[5.0], [0.0]], [[-0.75], [-3.0]]])

    np.testing.assert_array_equal(mac(a, b, c), expected)


def test_mac_rejects_fortran_contiguous_input():
    a = np.arange(8, dtype=np.float64).reshape(2, 2, 2)
    b = np.asfortranarray(a)
    c = np.zeros_like(a)
    assert b.flags.f_contiguous
    assert not b.flags.c_contiguous

    with pytest.raises(ValueError):
        mac(a, b, c)


def test_mac_leaves_overlapping_input_views_unchanged():
    storage = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float64)
    before = storage.copy()
    a = storage[:4].reshape(1, 2, 2)
    b = storage[1:5].reshape(1, 2, 2)
    c = storage[2:].reshape(1, 2, 2)

    out = mac(a, b, c)

    np.testing.assert_array_equal(out, [[[5.0, 10.0], [17.0, 26.0]]])
    assert not np.shares_memory(out, storage)
    out.fill(-1.0)
    np.testing.assert_array_equal(storage, before)
