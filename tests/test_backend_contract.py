import numpy as np
import pytest

from p3.backends import _check_numpy


@pytest.mark.parametrize("value", [
    np.zeros((1, 8, 64, 64), dtype=np.uint8), np.empty((0, 8, 64, 64), np.float32),
    np.zeros((8, 64, 64), np.float32), np.full((1, 8, 64, 64), np.nan, np.float32),
])
def test_invalid_model_input(value):
    with pytest.raises(ValueError):
        _check_numpy(value)


def test_strided_valid_input():
    batch = np.zeros((2, 8, 64, 128), dtype=np.float32)[:, :, :, ::2]
    assert _check_numpy(batch).flags.c_contiguous
