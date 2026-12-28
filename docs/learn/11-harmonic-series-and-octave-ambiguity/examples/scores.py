"""Other ways to score a pitch, and the note that a chord points to. For the side trips."""

import math
from collections.abc import Sequence
from fractions import Fraction

import numpy as np
from two_notes import Peaks


def product_score(peaks: Peaks, f0: int, harmonics: int = 4) -> float:
    return math.prod(peaks.get(n * f0, 0.0) for n in range(1, harmonics + 1))


def repeat_score(peaks: Peaks, f0: int) -> float:
    """The autocorrelation at a delay of one period of f0: each sine adds a^2/2 cos(2 pi f/f0)."""
    return sum(a**2 / 2 * math.cos(2 * math.pi * f / f0) for f, a in peaks.items())


def shared_partials(upper: Fraction, count: int = 60) -> Fraction:
    """The share of the partials of a note at `upper` times f0 that fall on partials of f0."""
    shared = [m for m in range(1, count + 1) if (m * upper).denominator == 1]
    return Fraction(len(shared), count)


def implied_note(chord: Sequence[int]) -> Fraction:
    """The best f0 that nobody plays. The chord is one sine per note, as whole-number ratios."""

    def score(f0: Fraction) -> float:
        return float(sum(f0 / tone for tone in chord if (tone / f0).denominator == 1))

    candidates = {Fraction(tone, n) for tone in chord for n in range(2, 21)} - set(chord)
    return max(candidates, key=score)


def largest_partial(b: float, tolerance_cents: float = 35.0) -> int:
    """How many partials of a string with stiffness b stay within the tolerance of n f0."""
    n = np.arange(1, 200)
    return int(np.sum(600 * np.log2(1 + b * n**2) <= tolerance_cents))
