"""Additive ideal string: a sum of decaying sines at exactly f_n = n f0 sqrt(1 + B n^2)."""

import numpy as np

from chordp.synth.signals import Signal, num_samples
from chordp.synth.strings import partial_frequencies

# Decay is specified as a T60 (time to fall by 60 dB, a factor of 1000 in amplitude).
_LN_1000 = float(np.log(1000.0))
# Each higher partial decays faster: T60_n = T60_1 / (1 + HIGHER_PARTIAL_DAMPING * (n - 1)).
HIGHER_PARTIAL_DAMPING = 0.25


def additive_string(
    f0: float,
    b: float,
    *,
    sr: int,
    duration: float,
    rng: np.random.Generator,
    decay_time: float = 3.0,
) -> Signal:
    """A plucked string as a sum of partials with amplitude 1/n and an exponential decay.

    `decay_time` is the T60 of the first partial in seconds. Each partial starts at a phase
    drawn from `rng`, so the same generator state gives the same samples.
    """
    if decay_time <= 0.0:
        raise ValueError(f"decay_time must be positive, got {decay_time}")
    freqs = partial_frequencies(f0, b, sr=sr)
    n = np.arange(1, len(freqs) + 1, dtype=np.float64)
    phases = rng.uniform(0.0, 2.0 * np.pi, size=len(freqs))
    t60 = decay_time / (1.0 + HIGHER_PARTIAL_DAMPING * (n - 1.0))
    t = np.arange(num_samples(sr, duration), dtype=np.float64) / sr
    y = np.zeros_like(t)
    for f, a, p, tau60 in zip(freqs, 1.0 / n, phases, t60, strict=True):
        y += a * np.exp(-_LN_1000 * t / tau60) * np.sin(2.0 * np.pi * f * t + p)
    return y
