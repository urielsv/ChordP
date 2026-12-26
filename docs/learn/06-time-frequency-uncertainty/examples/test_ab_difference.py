"""The numbers quoted in chapter 06 stay under the tolerance of `tests/test_stft.py`."""

import numpy as np
import pytest
from ab_difference import fft_difference, stft_difference, window_difference

from chordp.dsp.stft import StftConfig
from chordp.dsp.windows import WINDOW_NAMES, WindowName

EPS = float(np.finfo(np.float64).eps)
# Chapter 06 says "a few eps"; 16 eps is far from 1e-10 and still catches a real discrepancy.
FEW_EPS = 16 * EPS


@pytest.mark.parametrize("window", WINDOW_NAMES)
def test_stft_differs_from_librosa_by_a_few_eps(window: WindowName) -> None:
    assert stft_difference(StftConfig(n_fft=2048, window=window)) < FEW_EPS


@pytest.mark.parametrize("window", WINDOW_NAMES)
def test_windows_differ_from_scipys_by_at_most_one_ulp(window: WindowName) -> None:
    assert window_difference(window) <= EPS


def test_numpy_and_scipy_ffts_differ_by_a_few_eps() -> None:
    assert fft_difference(StftConfig()) < FEW_EPS
