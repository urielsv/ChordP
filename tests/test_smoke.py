"""Smoke tests: the packages import and the test toolchain works end to end."""

import importlib

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

PACKAGES = [
    "chordp",
    "chordp.dsp",
    "chordp.pitch",
    "chordp.tuning",
    "chordp.theory",
    "chordp.fretboard",
    "chordp.synth",
    "reference",
    "debugger",
]


@pytest.mark.parametrize("name", PACKAGES)
def test_package_is_importable(name: str) -> None:
    importlib.import_module(name)


@given(
    arrays(
        dtype=np.float64,
        shape=st.integers(min_value=1, max_value=256),
        elements=st.floats(min_value=-1.0, max_value=1.0),
    )
)
def test_inverse_fft_recovers_the_signal(x: npt.NDArray[np.float64]) -> None:
    np.testing.assert_allclose(np.real(np.fft.ifft(np.fft.fft(x))), x, atol=1e-12)
