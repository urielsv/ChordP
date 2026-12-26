"""Hear the same interval, a major third, low and high.

uv run python docs/learn/08-constant-q-transform/examples/low_thirds.py
"""

import numpy as np

from chordp.dsp.stft import RealArray
from chordp.synth.signals import sum_of_sines
from chordp.synth.strings import midi_to_hz
from chordp.synth.wav import write_wav

SR = 22_050


def ear_bandwidth(f: float) -> float:
    """Equivalent rectangular bandwidth of the ear's filter at `f` Hz (Glasberg and Moore)."""
    return 24.7 * (4.37 * f / 1000 + 1)


def third(midi: int) -> RealArray:
    """Two plain sines four semitones apart, 1.5 s."""
    pair = [midi_to_hz(midi), midi_to_hz(midi + 4)]
    return sum_of_sines(pair, [0.4, 0.4], sr=SR, duration=1.5)


if __name__ == "__main__":
    write_wav("low-thirds.wav", np.concatenate([third(m) for m in (40, 52, 64)]), sr=SR)
    print("low-thirds.wav: E2 with G#2, then E3 with G#3, then E4 with G#4")
