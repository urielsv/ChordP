"""The learning code of chapter 08 against the core's implementation."""

import numpy as np
import pytest
from constant_q import cqt_bin, q_factor, spectral_kernel, window_length

from chordp.dsp.cqt import CqtConfig, cqt_direct, cqt_frequencies, cqt_window_lengths

SR = 22_050


@pytest.mark.parametrize("bins_per_octave", [12, 24, 36, 48])
@pytest.mark.parametrize("sr", [SR, 44_100])
def test_the_windows_are_as_long_as_the_core_s(bins_per_octave: int, sr: int) -> None:
    config = CqtConfig(bins_per_octave=bins_per_octave)
    q = q_factor(bins_per_octave)
    lengths = [window_length(float(f), sr, q) for f in cqt_frequencies(sr, config)]
    assert lengths == cqt_window_lengths(sr, config).tolist()


@pytest.mark.parametrize("k", [0, 12, 100, 264])
def test_one_bin_matches_the_core(k: int) -> None:
    y = np.random.default_rng(0).standard_normal(SR)
    config = CqtConfig(hop_length=SR // 2)
    f = float(cqt_frequencies(SR, config)[k])
    expected = cqt_direct(y, SR, config)[k, 1]
    assert abs(cqt_bin(y, SR // 2, f, SR, q_factor(36)) - expected) < 1e-12


@pytest.mark.parametrize("f", [82.4, 440.0, 5000.0])
def test_the_spectral_kernel_gives_the_same_bin(f: float) -> None:
    n_fft = 32_768
    x = np.random.default_rng(1).standard_normal(n_fft)
    direct = cqt_bin(x, n_fft // 2, f, SR, q_factor(36))
    fast = np.sum(np.fft.fft(x) * spectral_kernel(f, SR, q_factor(36), n_fft))
    assert abs(fast - direct) < 1e-12
