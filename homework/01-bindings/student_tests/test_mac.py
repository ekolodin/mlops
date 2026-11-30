import numpy as np
import pytest

from tensor_ops import mac


def test_overlapping_slices():
    values = np.array([1.0, -2.0, 3.5, 4.0, -0.5, 2.0])
    a = values[:-2].reshape(2, 1, 2)
    b = values[1:-1].reshape(2, 1, 2)
    c = values[2:].reshape(2, 1, 2)

    np.testing.assert_array_equal(mac(a, b, c), [[[1.5, -3.0]], [[13.5, 0.0]]])


def test_empty_inputs_still_need_matching_shapes():
    a = np.empty((2, 0, 3))
    c = np.empty((2, 0, 1))
    with pytest.raises(ValueError):
        mac(a, a, c)


def test_same_readonly_input_three_times():
    a = np.array([[[-2.0, 0.5]]])
    a.flags.writeable = False
    out = mac(a, a, a)

    np.testing.assert_array_equal(out, [[[2.0, 0.75]]])
    assert not np.shares_memory(out, a)
    out.fill(0)
    np.testing.assert_array_equal(a, [[[-2.0, 0.5]]])


def test_equivalent_float64_dtype():
    dtype = np.dtype("float64", copy=True)
    a = np.full((1, 1, 1), 2.0, dtype=dtype)
    assert a.dtype == np.dtype("float64") and a.dtype is not np.dtype("float64")

    np.testing.assert_array_equal(mac(a, a, a), [[[6.0]]])
