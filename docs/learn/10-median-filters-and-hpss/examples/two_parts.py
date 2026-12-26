"""Write a strum and its two parts as WAV files, to hear them.

    uv run python docs/learn/10-median-filters-and-hpss/examples/two_parts.py [folder]

The files go to the current folder unless you give another: strum.wav, harmonic.wav and
percussive.wav. Both parts keep their true level, so the percussive one is quiet.
"""

import sys
from pathlib import Path

import numpy as np
from separation import SR, energy_share, separate

from chordp.dsp.stft import RealArray
from chordp.synth.chord import ChordConfig, render_chord
from chordp.synth.wav import write_wav
from debugger.settings import PRESETS


def strum() -> RealArray:
    """A C major strummed down, 30 ms from string to string."""
    config = ChordConfig(positions=PRESETS["C major"], synth="karplus-strong", strum_ms=30.0)
    y, _ = render_chord(config, sr=SR, seed=0)
    return y


def main(argv: list[str]) -> None:
    folder = Path(argv[0] if argv else ".")
    y = strum()
    harmonic, percussive = separate(y)
    for name, clip in (("strum", y), ("harmonic", harmonic), ("percussive", percussive)):
        write_wav(folder / f"{name}.wav", np.clip(clip, -1, 1), sr=SR)
        print(f"{name}.wav  {100 * energy_share(clip, y):5.1f} % of the energy")


if __name__ == "__main__":
    main(sys.argv[1:])
