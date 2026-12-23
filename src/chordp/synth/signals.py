"""Test signals: sines and sums of sines at an explicit sample rate, in float64."""

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

Signal = npt.NDArray[np.float64]


def num_samples(sr: int, duration: float) -> int:
    """Number of samples in `duration` seconds at `sr` Hz, rounded to the nearest sample."""
    if sr <= 0:
        raise ValueError(f"sr must be positive, got {sr}")
    if duration < 0:
        raise ValueError(f"duration must not be negative, got {duration}")
    return round(sr * duration)


def alias_frequency(freq: float, sr: int) -> float:
    """Frequency in [-sr/2, sr/2] at which a tone of `freq` Hz appears once sampled at `sr`.

    The sign is the direction of rotation of the phasor: a negative value is the same
    samples with the phase running backwards. Its absolute value is what a spectrum shows.
    """
    return freq - sr * round(freq / sr)


def sine(
    freq: float, *, sr: int, duration: float, amplitude: float = 1.0, phase: float = 0.0
) -> Signal:
    """`amplitude * sin(2 pi freq t + phase)` sampled at t = n / sr, n = 0 .. N-1."""
    t = np.arange(num_samples(sr, duration), dtype=np.float64) / sr
    return amplitude * np.sin(2.0 * np.pi * freq * t + phase)


def sum_of_sines(
    freqs: Sequence[float],
    amplitudes: Sequence[float],
    *,
    sr: int,
    duration: float,
    phases: Sequence[float] | None = None,
) -> Signal:
    """Sum of sines, one per entry of `freqs`. Phases default to zero."""
    if len(amplitudes) != len(freqs):
        raise ValueError(f"amplitudes has {len(amplitudes)} entries, freqs has {len(freqs)}")
    if phases is None:
        phases = [0.0] * len(freqs)
    if len(phases) != len(freqs):
        raise ValueError(f"phases has {len(phases)} entries, freqs has {len(freqs)}")
    y = np.zeros(num_samples(sr, duration), dtype=np.float64)
    for f, a, p in zip(freqs, amplitudes, phases, strict=True):
        y += sine(f, sr=sr, duration=duration, amplitude=a, phase=p)
    return y
