"""From frequency to note name, from pressure to decibels, and a note as a sum of partials.

Learning code for chapter 01. The project's own versions are in `src/chordp/synth/`.
"""

import numpy as np
import numpy.typing as npt

Signal = npt.NDArray[np.float64]

SR = 44100  # samples per second
NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def cents(f: float, reference: float) -> float:
    """How far `f` is above `reference`, in cents."""
    return 1200 * float(np.log2(f / reference))


def note_and_cents(f: float) -> tuple[str, float]:
    """The nearest note, and how many cents `f` is above it."""
    semitones = 12 * np.log2(f / 440)  # above A4
    nearest = round(semitones)
    octave, step = divmod(nearest + 57, 12)  # counted from C0, 57 semitones below A4
    return f"{NAMES[step]}{octave}", 100 * float(semitones - nearest)


def level_db(p: float, p_reference: float) -> float:
    """The level of a pressure amplitude against another one, in dB."""
    return 20 * float(np.log10(p / p_reference))


def add_levels(levels: list[float]) -> float:
    """The level of several unrelated sounds together: their intensities add."""
    intensities = 10 ** (np.array(levels) / 10)
    return 10 * float(np.log10(np.sum(intensities)))


def string_note(f0: float, partials: list[int], seconds: float = 2.0) -> Signal:
    """A decaying note made of the chosen partials of `f0`, with amplitudes 1/n.

    The last 0.05 s fade to silence. Without that you would hear a click at the end.
    """
    t = np.arange(round(SR * seconds)) / SR
    y = np.zeros(len(t))
    for n in partials:
        y += np.sin(2 * np.pi * n * f0 * t) / n
    fade = np.minimum(1, (t[-1] - t) / 0.05)
    return y * np.exp(-2 * t) * fade
