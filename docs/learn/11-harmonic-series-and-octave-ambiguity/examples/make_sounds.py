"""Write the sounds of chapter 11 as WAV files.

    uv run python docs/learn/11-harmonic-series-and-octave-ambiguity/examples/make_sounds.py

They go to `sounds/` in the current directory, or to the folder given. Git ignores WAV files.
"""

import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scores import implied_note

from chordp.synth.wav import write_wav

SR = 44100
Signal = NDArray[np.float64]


def note(f0: float, partials: int = 12, seconds: float = 1.5, start: float = 0.0) -> Signal:
    """Partials that fall as 1/n and fade together. `start` is a silence before the note."""
    t = np.arange(round(SR * (seconds - start))) / SR
    y = sum((np.sin(2 * np.pi * n * f0 * t) / n for n in range(1, partials + 1)), np.zeros(t.size))
    fade = np.minimum(1, t / 0.01) * np.exp(-2 * t) * np.minimum(1, t[::-1] / 0.05)
    return np.concatenate([np.zeros(round(SR * seconds) - t.size), 0.2 * y * fade])


def chord_and_implied(chord: Sequence[int], root_hz: float, root: int) -> Signal:
    """A chord of plain sines, and then the note that the summation finds under it."""
    unit = root_hz / root
    tones = sum((note(unit * tone, partials=1) for tone in chord), np.zeros(round(1.5 * SR)))
    return np.concatenate([tones, note(unit * float(implied_note(chord)))])


def sounds() -> dict[str, Signal]:
    a2 = note(110)
    return {
        # One sound or two? Listen without looking at the names.
        "pair-octave": a2 + note(220),
        "pair-fifth": a2 + note(165),
        "pair-major-third": a2 + note(137.5),
        "pair-tritone": a2 + note(110 * 2 ** (6 / 12)),
        # What gives the octave away: it arrives later, or it is out of tune.
        "octave-late": a2 + note(220, start=0.4),
        "octave-sharp": a2 + note(220 * 2 ** (30 / 1200)),
        # A major chord in its three orders. The second sound is the implied note.
        "chord-root-lowest": chord_and_implied((4, 5, 6), 220, 4),
        "chord-third-lowest": chord_and_implied((5, 6, 8), 440, 8),
        "chord-fifth-lowest": chord_and_implied((3, 4, 5), 440, 4),
    }


def main(folder: str = "sounds") -> None:
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    for name, y in sounds().items():
        write_wav(out / f"{name}.wav", y, sr=SR)
        print(out / f"{name}.wav")


if __name__ == "__main__":
    main(*sys.argv[1:])
