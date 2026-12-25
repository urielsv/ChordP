"""Measure the frequency of a peak with a long zero-padded FFT and parabolic interpolation.

Chapter 07 needs sub-bin accuracy before our STFT exists (#27). Zero padding only interpolates the
spectrum (it adds no information), and the parabola through the three bins around a peak of a
Hann-windowed tone gives the frequency to a small fraction of a bin.

    uv run python docs/learn/07-string-physics-and-karplus-strong/examples/measure.py
"""

import numpy as np
import numpy.typing as npt

PAD_TO = 1 << 20


def measure_peak(
    y: npt.NDArray[np.float64], *, sr: int, near: float, search_cents: float = 100.0
) -> float:
    """Frequency in Hz of the strongest peak within `search_cents` of `near`."""
    windowed = y * np.hanning(len(y))  # np.hanning is fine here: this is measurement, not core
    n_fft = max(PAD_TO, len(y))
    mag = np.abs(np.fft.rfft(windowed, n=n_fft))
    lo = int(np.floor(near * 2.0 ** (-search_cents / 1200.0) * n_fft / sr))
    hi = int(np.ceil(near * 2.0 ** (search_cents / 1200.0) * n_fft / sr))
    k = lo + int(np.argmax(mag[lo : hi + 1]))
    # Parabola through log-magnitudes: the vertex is the interpolated peak (in bins).
    a, b, c = np.log(mag[k - 1 : k + 2] + 1e-300)
    delta = 0.5 * (a - c) / (a - 2.0 * b + c)
    return float((k + delta) * sr / n_fft)


def cents(f: float, f_ref: float) -> float:
    return float(1200.0 * np.log2(f / f_ref))


def pitch_error_cents(
    f0: float, *, sr: int, fractional: bool, seed: int = 0, duration: float = 1.5
) -> float:
    """Cents between the f0 measured in a Karplus-Strong note (B = 0) and the target `f0`."""
    from chordp.synth.karplus_strong import karplus_strong

    y = karplus_strong(
        f0, 0.0, sr=sr, duration=duration, rng=np.random.default_rng(seed), fractional=fractional
    )
    skip = int(0.05 * sr)  # let the noise burst settle into the loop's modes
    return cents(measure_peak(y[skip:], sr=sr, near=f0), f0)


if __name__ == "__main__":
    for f0 in (82.41, 196.0, 440.0, 659.26, 1000.0):
        e_int = pitch_error_cents(f0, sr=44100, fractional=False)
        e_frac = pitch_error_cents(f0, sr=44100, fractional=True)
        print(f"{f0:8.2f} Hz  integer {e_int:+7.2f} cents  fractional {e_frac:+7.3f} cents")
