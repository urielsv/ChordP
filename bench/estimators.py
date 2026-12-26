"""Estimators for the bench: two trivial ones, and the note stage behind two transforms."""

from collections.abc import Sequence

import numpy as np

from chordp.dsp.stft import RealArray, StftConfig, stft
from chordp.dsp.windows import get_window
from chordp.pitch.notes import NoteConfig, frame_rms, harmonic_summation
from chordp.synth.signals import Signal

NOTE_N_FFT = 8192  # 372 ms at 22 050 Hz: partials of the low strings need close bins
LOG_BINS_PER_OCTAVE = 36
LOG_F_MIN = 65.4  # Hz, C2
LOG_BINS = 7 * LOG_BINS_PER_OCTAVE  # up to 8.3 kHz
LOG_FRAMES = 5


def silent(segment: Signal, *, sr: int) -> Sequence[float]:
    """Reports nothing: every pitch is missed."""
    return []


def loudest_peak(segment: Signal, *, sr: int) -> Sequence[float]:
    """The frequency of the largest bin of a Hann-windowed FFT: one note per strum at most."""
    magnitude = np.abs(np.fft.rfft(segment * np.hanning(len(segment))))
    bin_ = int(np.argmax(magnitude))
    return [bin_ * sr / len(segment)] if bin_ > 0 else []


def harmonic_summation_stft(segment: Signal, *, sr: int) -> Sequence[float]:
    """The note stage on the STFT, averaged over the strum."""
    y = np.pad(segment, (0, max(0, NOTE_N_FFT - len(segment))))
    spectrum = np.abs(stft(y, sr, StftConfig(n_fft=NOTE_N_FFT, center=False)))
    frequencies = np.arange(len(spectrum)) * sr / NOTE_N_FFT
    return harmonic_summation(frame_rms(spectrum), frequencies, NoteConfig()).frequencies


def log_spaced_magnitudes(segment: Signal, *, sr: int) -> tuple[RealArray, RealArray]:
    """Magnitudes on logarithmic bins, and the bins in Hz, straight from the definition.

    A plain constant-Q analysis: each bin correlates the signal with a windowed phasor about 51
    cycles long, at `LOG_FRAMES` places. It shows that the note stage takes any bin spacing.
    """
    frequencies = LOG_F_MIN * 2.0 ** (np.arange(LOG_BINS) / LOG_BINS_PER_OCTAVE)
    q = 1.0 / (2.0 ** (1.0 / LOG_BINS_PER_OCTAVE) - 1.0)
    out = np.empty((LOG_BINS, LOG_FRAMES))
    for k, f in enumerate(frequencies):
        length = min(len(segment), round(q * sr / f))
        window = get_window("hann", length)
        kernel = window * np.exp(-2j * np.pi * f * np.arange(length) / sr) / window.sum()
        starts = np.linspace(0, len(segment) - length, LOG_FRAMES).astype(int)
        out[k] = [abs(np.dot(kernel, segment[s : s + length])) for s in starts]
    return frame_rms(out), frequencies


def harmonic_summation_log(segment: Signal, *, sr: int) -> Sequence[float]:
    """The same note stage and settings on logarithmic bins."""
    return harmonic_summation(*log_spaced_magnitudes(segment, sr=sr), NoteConfig()).frequencies
