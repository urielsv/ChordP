"""Guitar strings: standard tuning, the frequency of a (string, fret) pair, stiff-string partials.

String 0 is the lowest-pitched string (E2, the "6th string" of guitar tabs), string 5 the highest
(E4). Frequencies follow equal temperament with A4 = 440 Hz.
"""

import numpy as np

from chordp.synth.signals import Signal

STANDARD_TUNING_MIDI: tuple[int, ...] = (40, 45, 50, 55, 59, 64)  # E2 A2 D3 G3 B3 E4
NUM_STRINGS = len(STANDARD_TUNING_MIDI)
MAX_FRET = 24

# Illustrative open-string inharmonicity coefficients, lowest string first. Real values depend on
# the gauge, the tension and the winding; these are in the range reported for steel guitar
# strings (1e-5 to 1e-3) and grow towards the plain, thinner-but-shorter-wavelength strings.
OPEN_STRING_B: tuple[float, ...] = (2e-5, 3e-5, 5e-5, 1e-4, 2e-4, 3e-4)


def midi_to_hz(midi: float) -> float:
    """Equal-temperament frequency of a MIDI note number (A4 = 69 = 440 Hz)."""
    return 440.0 * 2.0 ** ((midi - 69.0) / 12.0)


def cents_between(f: float, f_ref: float) -> float:
    """Signed distance in cents from `f_ref` to `f`: 1200 log2(f / f_ref)."""
    return 1200.0 * float(np.log2(f / f_ref))


def midi_note(string: int, fret: int) -> int:
    """MIDI note number of a position in standard tuning."""
    if not 0 <= string < NUM_STRINGS:
        raise ValueError(f"string must be in [0, {NUM_STRINGS - 1}], got {string}")
    if not 0 <= fret <= MAX_FRET:
        raise ValueError(f"fret must be in [0, {MAX_FRET}], got {fret}")
    return STANDARD_TUNING_MIDI[string] + fret


def string_inharmonicity(string: int, fret: int) -> float:
    """Inharmonicity coefficient B of the sounding part of a string.

    B is proportional to 1 / L^2, and a fret at semitone k leaves a length L0 / 2^(k/12), so B
    grows by 2^(k/6) from the open string.
    """
    midi_note(string, fret)  # validates
    return OPEN_STRING_B[string] * 2.0 ** (fret / 6.0)


def partial_frequencies(f0: float, b: float, *, sr: int) -> Signal:
    """Partials f_n = n f0 sqrt(1 + B n^2) that lie strictly below the Nyquist frequency.

    Partials at or above sr / 2 are dropped: they would alias onto frequencies that are not
    partials of the string (see chapter 03).
    """
    if f0 <= 0.0:
        raise ValueError(f"f0 must be positive, got {f0}")
    if b < 0.0:
        raise ValueError(f"b must not be negative, got {b}")
    if sr <= 0:
        raise ValueError(f"sr must be positive, got {sr}")
    n = np.arange(1, int(sr / (2.0 * f0)) + 2, dtype=np.float64)
    f = n * f0 * np.sqrt(1.0 + b * n * n)
    return f[f < sr / 2.0]
