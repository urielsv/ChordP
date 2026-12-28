"""Hear what two bins of the CQT know about a note repeated four times per second.

uv run python docs/learn/08-constant-q-transform/examples/repeated_note.py
"""

import numpy as np

from chordp.dsp.cqt import CqtConfig, cqt_kernel
from chordp.dsp.stft import RealArray
from chordp.synth.additive import additive_string
from chordp.synth.signals import sine
from chordp.synth.strings import midi_to_hz
from chordp.synth.wav import write_wav

SR = 22_050
HOP = 128
BINS = {"E2, first partial": 12, "E5, eighth partial": 120}  # 36 bins per octave from C2


def repeated_note() -> RealArray:
    """The open low E, struck and damped every quarter of a second, for 2 s."""
    rng = np.random.default_rng(0)
    f0 = midi_to_hz(40)
    return np.concatenate(
        [additive_string(f0, 0.0, sr=SR, duration=0.25, rng=rng, decay_time=0.5) for _ in range(8)]
    )


def bin_levels(y: RealArray) -> dict[str, RealArray]:
    """The magnitude of the two bins over time, one value per frame."""
    spec = np.abs(cqt_kernel(y, SR, CqtConfig(hop_length=HOP)))
    return {name: spec[k] for name, k in BINS.items()}


def as_loudness(level: RealArray, n_samples: int) -> RealArray:
    """A 440 Hz tone, easy to hear on any speaker, that gets as loud as the bin says."""
    volume = np.interp(np.arange(n_samples), np.arange(len(level)) * HOP, level / level.max())
    return volume * sine(440.0, sr=SR, duration=n_samples / SR)


def faded(y: RealArray) -> RealArray:
    """The sound with 5 ms ramps at its two ends, so that starting or stopping doesn't click."""
    n = np.arange(len(y))
    return y * np.minimum(1.0, np.minimum(n, n[::-1]) / (0.005 * SR))


def listening_clip() -> RealArray:
    """The string, then a tone as loud as the E2 bin, then one as loud as the E5 bin.

    Only the ends of the three parts are faded. The strikes inside stay as sharp as they are.
    """
    clip = repeated_note()
    parts = [clip / np.abs(clip).max()]
    parts += [as_loudness(level, len(clip)) for level in bin_levels(clip).values()]
    return 0.8 * np.concatenate([faded(part) for part in parts])


if __name__ == "__main__":
    write_wav("repeated-note.wav", listening_clip(), sr=SR)
    print("repeated-note.wav: the string, then the E2 bin, then the E5 bin (2 s each)")
