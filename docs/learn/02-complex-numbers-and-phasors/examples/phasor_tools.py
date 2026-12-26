"""Waves as phasors: add them, average them, and listen to two that are almost equal.

Learning code for chapter 02.

    uv run python docs/learn/02-complex-numbers-and-phasors/examples/phasor_tools.py

writes `beats.wav`: 440 Hz with a second tone that is 1, 4, 15, 40 and 110 Hz higher.
"""

import numpy as np
import numpy.typing as npt

from chordp.synth.wav import write_wav

SR = 44100  # samples per second


def add_waves(waves: list[tuple[float, float]]) -> tuple[float, float]:
    """Amplitude and phase of a sum of A cos(θ + φ), all of the same frequency."""
    total = sum(a * np.exp(1j * phi) for a, phi in waves)
    return float(np.abs(total)), float(np.angle(total))


def average_turning(turns: float, samples: int) -> complex:
    """Average of `samples` points of a phasor that makes `turns` turns in total."""
    n = np.arange(samples)
    points = np.exp(2j * np.pi * turns * n / samples)
    return complex(np.mean(points))


def two_tones(f1: float, f2: float, seconds: float = 3.0) -> npt.NDArray[np.float64]:
    """Two cosines of the same amplitude, faded in and out to avoid clicks."""
    t = np.arange(round(SR * seconds)) / SR
    fade = np.minimum(1, np.minimum(t, t[::-1]) / 0.05)
    return 0.4 * fade * (np.cos(2 * np.pi * f1 * t) + np.cos(2 * np.pi * f2 * t))


if __name__ == "__main__":
    pairs = [two_tones(440, 440 + d) for d in (1, 4, 15, 40, 110)]
    write_wav("beats.wav", np.concatenate(pairs), sr=SR)
    print("beats.wav")
