"""Our median filter against `scipy.ndimage.median_filter`, which `librosa.decompose.hpss` runs."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from scipy.ndimage import median_filter as scipy_median_filter

from chordp.dsp.median import median_filter


def test_each_output_is_the_median_of_its_neighbourhood() -> None:
    x = np.array([[1.0, 9.0, 2.0, 3.0, 4.0]])
    # Edges mirror the array, edge value included: 1 | 1 9 2 3 4 | 4
    np.testing.assert_array_equal(median_filter(x, 3, axis=1), [[1.0, 2.0, 3.0, 3.0, 4.0]])


def test_the_axis_picks_the_direction() -> None:
    line = np.zeros((9, 9))
    line[4, :] = 1.0  # a horizontal line: steady along axis 1, a spike along axis 0
    np.testing.assert_array_equal(median_filter(line, 5, axis=1), line)
    np.testing.assert_array_equal(median_filter(line, 5, axis=0), np.zeros((9, 9)))


@given(
    seed=st.integers(0, 2**32 - 1),
    rows=st.integers(1, 12),
    cols=st.integers(1, 12),
    mirrors=st.floats(0.0, 3.0),  # half a kernel, in lengths of the filtered axis
    axis=st.sampled_from([0, 1]),
)
def test_matches_scipy_reflect_mode_exactly(
    seed: int, rows: int, cols: int, mirrors: float, axis: int
) -> None:
    x = np.random.default_rng(seed).integers(0, 5, (rows, cols)).astype(np.float64)
    size = 2 * int(mirrors * x.shape[axis]) + 1
    footprint = (size, 1) if axis == 0 else (1, size)
    expected = scipy_median_filter(x, size=footprint, mode="reflect")
    np.testing.assert_array_equal(median_filter(x, size, axis=axis), expected)


def test_a_kernel_many_times_longer_than_the_array_keeps_mirroring() -> None:
    """scipy 1.18 gets this wrong (kernel about eight times the line), so the oracle is the math."""
    x = np.array([4.0, 3.0])
    # Mirrored forever: ... 4 4 3 3 | 4 3 | 3 4 4 3 3 ... Around the 4, 17 values hold nine 4s.
    np.testing.assert_array_equal(median_filter(x, 17, axis=0), [4.0, 3.0])


@pytest.mark.parametrize("size", [0, -1, 4])
def test_the_size_must_be_odd_and_positive(size: int) -> None:
    with pytest.raises(ValueError, match="odd"):
        median_filter(np.ones((3, 3)), size, axis=0)
