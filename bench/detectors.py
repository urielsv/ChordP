"""Onset detectors for the bench: our stages wired with their default configs."""

from collections.abc import Sequence

from chordp.dsp.onsets import detect_onsets, pick_onsets, spectral_flux
from chordp.dsp.stft import stft
from chordp.synth.signals import Signal


def spectral_flux_onsets(y: Signal, *, sr: int) -> Sequence[float]:
    """Our STFT, onset strength and picking, all at their defaults."""
    found = detect_onsets(y, sr, stft=stft, strength=spectral_flux, picking=pick_onsets)
    return [float(t) for t in found.times]
