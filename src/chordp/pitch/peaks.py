"""Spectral peaks of one spectrum, with frequencies finer than its bins.

A sine shows up as a bump a few bins wide. The largest bin says where the bump is to within half a
bin. A parabola through that bin and its two neighbours, on log magnitude, says it to within a few
hundredths of a bin (with a Hann window; without one the error is ten times larger):

    delta = (a - c) / (2 (a - 2 b + c)),   a, b, c = log |X| at bins k-1, k, k+1

`delta` counts bins, so it does not matter how they are spaced. The frequency of each bin is an
input, and the fractional bin is turned into Hz at the end.
"""

from dataclasses import dataclass

import numpy as np

from chordp.dsp.stft import RealArray


@dataclass(frozen=True)
class PeakConfig:
    """`range_db`: peaks quieter than this many dB below the largest bin are dropped."""

    range_db: float = 50.0

    def __post_init__(self) -> None:
        if not (np.isfinite(self.range_db) and self.range_db > 0.0):
            raise ValueError(f"range_db must be positive, got {self.range_db}")


@dataclass(frozen=True)
class SpectralPeaks:
    """Peaks in order of frequency. Magnitudes have the unit of the spectrum they come from."""

    frequencies: RealArray  # Hz
    magnitudes: RealArray


def nearest_note(frequency: float) -> tuple[int, float]:
    """The MIDI number of the closest equal-tempered note, and the deviation from it in cents."""
    midi = 69.0 + 12.0 * float(np.log2(frequency / 440.0))
    nearest = round(midi)
    return nearest, 100.0 * (midi - nearest)


def find_peaks(magnitudes: RealArray, frequencies: RealArray, config: PeakConfig) -> SpectralPeaks:
    """Local maxima of `magnitudes`, refined by a parabola. `frequencies` is the Hz of each bin."""
    m, f = np.asarray(magnitudes, dtype=np.float64), np.asarray(frequencies, dtype=np.float64)
    if m.ndim != 1 or m.shape != f.shape:
        raise ValueError(f"need two 1-D arrays of one shape, got {m.shape} and {f.shape}")
    if not (np.all(np.isfinite(m)) and np.all(np.isfinite(f))):
        raise ValueError("magnitudes and frequencies must be finite")
    if np.any(m < 0.0):
        raise ValueError("magnitudes must not be negative")
    if np.any(np.diff(f) <= 0.0):
        raise ValueError("frequencies must be increasing")
    loudest = float(m.max(initial=0.0))
    if len(m) < 3 or loudest == 0.0:
        return SpectralPeaks(np.zeros(0), np.zeros(0))

    middle = m[1:-1]
    is_peak = (middle > m[:-2]) & (middle >= m[2:])
    is_peak &= middle >= loudest * 10.0 ** (-config.range_db / 20.0)
    k = np.flatnonzero(is_peak) + 1

    log_m = np.log(np.maximum(m, loudest * 1e-15))  # the floor keeps log(0) out of the parabola
    a, b, c = log_m[k - 1], log_m[k], log_m[k + 1]
    delta = 0.5 * (a - c) / (a - 2.0 * b + c)
    height = b - 0.25 * (a - c) * delta
    # Hz at bin k + delta: a parabola through the three bin frequencies. On evenly spaced bins the
    # second term is zero and this is f[k] + delta * spacing.
    hz = f[k] + 0.5 * delta * (f[k + 1] - f[k - 1])
    hz += 0.5 * delta**2 * (f[k + 1] - 2.0 * f[k] + f[k - 1])
    return SpectralPeaks(hz, np.exp(height))
