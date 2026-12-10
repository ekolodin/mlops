import numpy as np
import pytest

from tensor_ops import mac


def test_preserves_small_remainder_after_cancellation():
    scale = 2**40
    a = np.array([[[scale, -scale]]], dtype=np.float64)
    b = np.array([[[2, 2]]], dtype=np.float64)
    c = np.array([[[-2 * scale + 3, 2 * scale - 5]]], dtype=np.float64)

    np.testing.assert_array_equal(mac(a, b, c), [[[3.0, -5.0]]])


def test_rejects_fortran_contiguous_input():
    a = np.ones((2, 3, 4), dtype=np.float64)
    b = np.asfortranarray(a)
    c = np.zeros_like(a)
    assert b.flags.f_contiguous and not b.flags.c_contiguous

    with pytest.raises(ValueError):
        mac(a, b, c)


def test_same_array_can_be_passed_as_all_three_inputs():
    x = np.array([[[1.0, 2.0, 3.0]]], dtype=np.float64)
    before = x.copy()

    out = mac(x, x, x)

    np.testing.assert_array_equal(out, [[[2.0, 6.0, 12.0]]])
    assert not np.shares_memory(out, x)

    out.fill(-1.0)
    np.testing.assert_array_equal(x, before)
