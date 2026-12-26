"""The learning implementations against `numpy.fft`, plus the operation counts of the doc."""

import numpy as np
import pytest
from dft_fft import (
    dft_bin,
    dft_matrix,
    fft_radix2,
    multiplications_naive,
    multiplications_radix2,
    naive_dft,
)
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

# Lengths 1, 2, 4, ..., 1024.
POWERS_OF_TWO = st.integers(min_value=0, max_value=10).map(lambda k: 2**k)
FINITE = st.floats(min_value=-1.0, max_value=1.0, allow_nan=False)


@st.composite
def real_signals(draw: st.DrawFn) -> np.ndarray:
    n = draw(POWERS_OF_TWO)
    return draw(hnp.arrays(np.float64, n, elements=FINITE))


@st.composite
def complex_signals(draw: st.DrawFn) -> np.ndarray:
    n = draw(POWERS_OF_TWO)
    re = draw(hnp.arrays(np.float64, n, elements=FINITE))
    im = draw(hnp.arrays(np.float64, n, elements=FINITE))
    return re + 1j * im


@given(complex_signals())
def test_naive_dft_matches_numpy(x: np.ndarray) -> None:
    np.testing.assert_allclose(naive_dft(x), np.fft.fft(x), atol=1e-9)


@given(complex_signals(), st.integers(min_value=0, max_value=2000))
def test_dft_bin_is_one_output_of_the_dft(x: np.ndarray, k: int) -> None:
    k %= len(x)
    np.testing.assert_allclose(dft_bin(x, k), np.fft.fft(x)[k], atol=1e-9)


@given(complex_signals())
def test_fft_radix2_matches_numpy(x: np.ndarray) -> None:
    np.testing.assert_allclose(fft_radix2(x), np.fft.fft(x), atol=1e-9)


@given(real_signals())
def test_real_input_gives_conjugate_symmetric_spectrum(x: np.ndarray) -> None:
    spectrum = fft_radix2(x)
    mirrored = np.conj(spectrum[(-np.arange(len(x))) % len(x)])
    np.testing.assert_allclose(spectrum, mirrored, atol=1e-9)


@pytest.mark.parametrize("n", [3, 5, 6, 12, 100, 1000])
def test_fft_radix2_rejects_non_power_of_two(n: int) -> None:
    with pytest.raises(ValueError, match="power of two"):
        fft_radix2(np.ones(n))


def test_fft_radix2_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="power of two"):
        fft_radix2(np.ones(0))


def test_naive_dft_accepts_any_length() -> None:
    x = np.random.default_rng(0).standard_normal(12)
    np.testing.assert_allclose(naive_dft(x), np.fft.fft(x), atol=1e-9)


def test_inputs_are_not_modified() -> None:
    x = np.arange(8, dtype=np.float64)
    before = x.copy()
    fft_radix2(x)
    naive_dft(x)
    np.testing.assert_array_equal(x, before)


def test_dft_matrix_rows_are_orthogonal_phasors() -> None:
    n = 8
    w = dft_matrix(n)
    np.testing.assert_allclose(w @ w.conj().T, n * np.eye(n), atol=1e-12)


@pytest.mark.parametrize("k", range(1, 11))
def test_radix2_multiplications_are_n_over_two_log_n(k: int) -> None:
    n = 2**k
    assert multiplications_radix2(n) == n * k // 2
    assert multiplications_naive(n) == n * n
