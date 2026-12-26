"""The constant-Q transform one bin at a time, as in chapter 08."""

import numpy as np

from chordp.dsp.stft import ComplexArray, RealArray
from chordp.dsp.windows import hann


def q_factor(bins_per_octave: int) -> float:
    """How many cycles of its own frequency each window holds."""
    return 1 / (2 ** (1 / bins_per_octave) - 1)


def cqt_bin(x: RealArray, center: int, f: float, sr: int, q: float) -> complex:
    """One bin: the weighted mean of the samples around `center`, turned backwards at `f`."""
    half = round(q * sr / f) // 2
    n = np.arange(-half, half + 1)
    w = hann(len(n))
    return complex(np.sum(w * x[center + n] * np.exp(-2j * np.pi * f * n / sr)) / np.sum(w))


def spectral_kernel(f: float, sr: int, q: float, n_fft: int) -> ComplexArray:
    """What multiplies the FFT of a frame to give the same bin (centered on n_fft // 2)."""
    half = round(q * sr / f) // 2
    n = np.arange(-half, half + 1)
    w = hann(len(n))
    g = np.zeros(n_fft, dtype=np.complex128)
    g[n_fft // 2 + n] = w * np.exp(-2j * np.pi * f * n / sr) / np.sum(w)
    return np.fft.ifft(g)
