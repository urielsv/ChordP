"""Write the sounds of chapter 01 as WAV files.

    uv run python docs/learn/01-sound-pitch-and-decibels/examples/make_sounds.py [folder]

The default folder is `sounds/` in the current directory. Git ignores WAV files.
"""

import sys
from pathlib import Path

import numpy as np
from notes_and_levels import SR, Signal, string_note

from chordp.synth.wav import write_wav

LOW_E = 440 * 2 ** (-29 / 12)
SILENCE = np.zeros(SR // 4)


def tone(f: float, amplitude: float = 0.5, seconds: float = 0.5) -> Signal:
    """A plain sine, with 10 ms ramps at both ends. Without them you would hear a click."""
    t = np.arange(round(SR * seconds)) / SR
    ramp = np.minimum(1, np.minimum(t, t[::-1]) / 0.01)
    return amplitude * ramp * np.sin(2 * np.pi * f * t)


def in_a_row(*parts: Signal) -> Signal:
    return np.concatenate([piece for part in parts for piece in (part, SILENCE)])


def sounds() -> dict[str, Signal]:
    everything = list(range(1, 13))
    chord = {"pure": (1, 5 / 4, 3 / 2), "frets": (1, 2 ** (4 / 12), 2 ** (7 / 12))}
    return {
        # Seven tones from 110 to 440 Hz, by equal differences and by equal ratios.
        "steps-same-hertz": in_a_row(*(tone(110 + 55 * k) for k in range(7))),
        "steps-same-ratio": in_a_row(*(tone(110 * 2 ** (k / 3)) for k in range(7))),
        # Six tones from amplitude 0.1 to 0.6, by equal differences and by equal ratios (3.1 dB).
        "louder-same-pressure": in_a_row(*(tone(440, 0.1 * k) for k in range(1, 7))),
        "louder-same-decibels": in_a_row(*(tone(440, 0.1 * 6 ** (k / 5)) for k in range(6))),
        # The low E, and what is left of it when a finger rests over a fret.
        "touch": in_a_row(
            *(string_note(LOW_E, [n for n in everything if n % m == 0]) for m in (1, 2, 3, 4))
        ),
        "missing-fundamental": in_a_row(
            string_note(LOW_E, everything),
            string_note(LOW_E, everything[1:]),
            string_note(LOW_E, [1]),
        ),
        # The same three-note chord twice: ratios 4:5:6, then the notes of the frets.
        "chord-pure-then-frets": in_a_row(
            *(
                sum((string_note(220 * r, list(range(1, 9)), 4) for r in ratios), np.zeros(4 * SR))
                for ratios in chord.values()
            )
        ),
    }


def main(folder: str = "sounds") -> None:
    path = Path(folder)
    path.mkdir(parents=True, exist_ok=True)
    for name, y in sounds().items():
        if np.max(np.abs(y)) > 1:
            y = 0.8 * y / np.max(np.abs(y))
        write_wav(path / f"{name}.wav", y, sr=SR)
        print(path / f"{name}.wav")


if __name__ == "__main__":
    main(*sys.argv[1:])
