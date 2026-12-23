"""Analysis windows: closed forms, symmetry, periodic/symmetric relation and side-lobe levels."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from chordp.dsp.windows import (
    WINDOW_NAMES,
    WindowName,
    blackman,
    get_window,
    hamming,
    hann,
    rectangular,
)

NAMES = st.sampled_from(WINDOW_NAMES)
LENGTHS = st.integers(min_value=2, max_value=2048)

# Highest side lobe relative to the main-lobe peak, in dB (Harris 1978, table I).
TEXTBOOK_SIDE_LOBE_DB: dict[WindowName, float] = {
    "rectangular": -13.3,
    "hann": -31.5,
    "hamming": -42.7,
    "blackman": -58.1,
}
# The textbook values are for N -> infinity and exact coefficients. At N = 256 with the
# rounded Hamming (0.54) and Blackman (0.42, 0.5, 0.08) coefficients the measured values
# stay within 0.5 dB.
SIDE_LOBE_TOL_DB = 0.5


def side_lobe_db(w: np.ndarray, pad: int = 64) -> float:
    """Highest side lobe in dB below the peak, from a zero-padded FFT.

    The main lobe ends at the first local minimum of the magnitude; everything after it
    is side lobe.
    """
    mag = np.abs(np.fft.rfft(w, n=len(w) * pad))
    first_min = int(np.argmax((mag[1:-1] < mag[:-2]) & (mag[1:-1] <= mag[2:]))) + 1
    return float(20.0 * np.log10(mag[first_min:].max() / mag[0]))


@pytest.mark.parametrize("name", WINDOW_NAMES)
def test_float64_and_length(name: WindowName) -> None:
    w = get_window(name, 10)
    assert w.dtype == np.float64
    assert w.shape == (10,)


def test_rectangular_is_all_ones() -> None:
    np.testing.assert_array_equal(rectangular(7), np.ones(7))


def test_closed_form_values_symmetric_n5() -> None:
    # N = 5 symmetric: k / (N - 1) = 0, 1/4, 1/2, 3/4, 1.
    np.testing.assert_allclose(hann(5, periodic=False), [0.0, 0.5, 1.0, 0.5, 0.0], atol=1e-15)
    np.testing.assert_allclose(
        hamming(5, periodic=False), [0.08, 0.54, 1.0, 0.54, 0.08], atol=1e-15
    )
    np.testing.assert_allclose(blackman(5, periodic=False), [0.0, 0.34, 1.0, 0.34, 0.0], atol=1e-15)


def test_closed_form_values_periodic_n4() -> None:
    # N = 4 periodic: k / N = 0, 1/4, 1/2, 3/4.
    np.testing.assert_allclose(hann(4), [0.0, 0.5, 1.0, 0.5], atol=1e-15)
    np.testing.assert_allclose(hamming(4), [0.08, 0.54, 1.0, 0.54], atol=1e-15)
    np.testing.assert_allclose(blackman(4), [0.0, 0.34, 1.0, 0.34], atol=1e-15)


def test_periodic_is_the_default() -> None:
    np.testing.assert_array_equal(hann(8), hann(8, periodic=True))
    np.testing.assert_array_equal(get_window("hann", 8), hann(8))


@pytest.mark.parametrize("name", WINDOW_NAMES)
def test_degenerate_lengths(name: WindowName) -> None:
    assert get_window(name, 0).shape == (0,)
    np.testing.assert_array_equal(get_window(name, 1), [1.0])
    np.testing.assert_array_equal(get_window(name, 1, periodic=False), [1.0])


def test_negative_length_is_rejected() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        hann(-1)


def test_unknown_name_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown window"):
        get_window("kaiser", 8)  # pyright: ignore[reportArgumentType]


@given(name=NAMES, n=LENGTHS)
def test_symmetric_windows_are_symmetric(name: WindowName, n: int) -> None:
    w = get_window(name, n, periodic=False)
    np.testing.assert_allclose(w, w[::-1], atol=1e-12)


@given(name=NAMES, n=LENGTHS)
def test_periodic_is_the_symmetric_window_without_its_last_sample(name: WindowName, n: int) -> None:
    np.testing.assert_allclose(
        get_window(name, n), get_window(name, n + 1, periodic=False)[:n], atol=1e-12
    )


@given(name=NAMES, n=LENGTHS, periodic=st.booleans())
def test_values_stay_in_the_unit_range_with_peak_one(
    name: WindowName, n: int, periodic: bool
) -> None:
    w = get_window(name, n, periodic=periodic)
    assert w.min() >= -1e-12
    assert w.max() <= 1.0 + 1e-12
    # The centre sample k = M / 2 exists when M is even: n even (periodic) or n odd (symmetric).
    if (n % 2 == 0) == periodic:
        assert w.max() == pytest.approx(1.0, abs=1e-12)


@given(n=st.integers(min_value=2, max_value=2048).filter(lambda n: n % 2 == 0))
def test_periodic_even_window_peaks_at_n_over_2(n: int) -> None:
    for name in ("hann", "hamming", "blackman"):
        assert int(np.argmax(get_window(name, n))) == n // 2


@pytest.mark.parametrize("name", WINDOW_NAMES)
def test_highest_side_lobe_matches_the_textbook(name: WindowName) -> None:
    measured = side_lobe_db(get_window(name, 256))
    assert measured == pytest.approx(TEXTBOOK_SIDE_LOBE_DB[name], abs=SIDE_LOBE_TOL_DB)


@pytest.mark.parametrize(
    ("name", "null_to_null_bins"),
    [("rectangular", 2), ("hann", 4), ("hamming", 4), ("blackman", 6)],
)
def test_main_lobe_width_in_bins(name: WindowName, null_to_null_bins: int) -> None:
    n, pad = 256, 64
    mag = np.abs(np.fft.rfft(get_window(name, n), n=n * pad))
    first_min = int(np.argmax((mag[1:-1] < mag[:-2]) & (mag[1:-1] <= mag[2:]))) + 1
    # The main lobe spans -first_min .. +first_min padded bins; one bin is `pad` padded bins.
    width = 2 * first_min / pad
    # Hamming's first null sits slightly off 2 bins, so allow a tenth of a bin.
    assert width == pytest.approx(null_to_null_bins, abs=0.1)
