"""Trivial estimators, to try the bench before the pipeline has a real one."""

from collections.abc import Sequence

import numpy as np

from chordp.synth.signals import Signal


def silent(segment: Signal, *, sr: int) -> Sequence[float]:
    """Reports nothing: every pitch is missed."""
    return []


def loudest_peak(segment: Signal, *, sr: int) -> Sequence[float]:
    """The frequency of the largest bin of a Hann-windowed FFT: one note per strum at most."""
    magnitude = np.abs(np.fft.rfft(segment * np.hanning(len(segment))))
    bin_ = int(np.argmax(magnitude))
    return [bin_ * sr / len(segment)] if bin_ > 0 else []
