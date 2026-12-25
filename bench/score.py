"""Score the pitches an estimator reports for one strum against the ground truth.

A strum is a set of pitches, octave included. A truth pitch is one equal-tempered note with the
true frequencies (`f0_hz`) of the strings that play it; estimates are grouped by their nearest
note. So two strings, or two estimates, of the same pitch count once. An estimate matches a
pitch if it is within the tolerance of one of its strings, and `mir_eval.util.match_events`
finds the largest one-to-one matching, as `mir_eval.multipitch` does.

An unmatched estimate is an octave error if it is within the tolerance of a true string moved by
one or more octaves, and an extra note otherwise.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import mir_eval
import numpy as np

from chordp.synth.chord import NoteTruth

DEFAULT_TOLERANCE_CENTS = 50.0


@dataclass(frozen=True)
class Score:
    """Counts of pitches. Scores of several strums add up, and the ratios come from the sums."""

    matched: int = 0
    missed: int = 0
    octave: int = 0  # wrong estimates with the right pitch class in the wrong octave
    extra: int = 0  # every other wrong estimate

    def __add__(self, other: "Score") -> "Score":
        return Score(
            self.matched + other.matched,
            self.missed + other.missed,
            self.octave + other.octave,
            self.extra + other.extra,
        )

    @property
    def recall(self) -> float:
        """Matched over true pitches; 0 when there are none."""
        total = self.matched + self.missed
        return self.matched / total if total else 0.0

    @property
    def precision(self) -> float:
        """Matched over estimated pitches; 0 when there are none, as in mir_eval."""
        total = self.matched + self.octave + self.extra
        return self.matched / total if total else 0.0


def score_strum(
    truth: Sequence[NoteTruth],
    estimates_hz: Sequence[float],
    *,
    tolerance_cents: float = DEFAULT_TOLERANCE_CENTS,
) -> Score:
    """Compare the estimated frequencies (Hz) of one strum with its notes."""
    if not tolerance_cents > 0.0:
        raise ValueError(f"tolerance_cents must be positive, got {tolerance_cents}")
    estimates = np.asarray(estimates_hz, dtype=np.float64)
    if not np.all(np.isfinite(estimates) & (estimates > 0.0)):
        raise ValueError(f"estimates must be finite positive frequencies, got {estimates}")

    # One group per pitch, holding the continuous MIDI values of its strings or estimates.
    true_groups: dict[int, list[float]] = {}
    for note in truth:
        true_groups.setdefault(note.midi, []).append(float(mir_eval.util.hz_to_midi(note.f0_hz)))
    est_groups: dict[int, list[float]] = {}
    for midi in mir_eval.util.hz_to_midi(estimates):
        est_groups.setdefault(round(float(midi)), []).append(float(midi))
    refs = list(true_groups.values())
    ests = list(est_groups.values())
    window = tolerance_cents / 100.0  # semitones

    def within(est: list[float], ref: list[float], *, octaves_apart: bool) -> bool:
        for e in est:
            for r in ref:
                shift = 12 * round((e - r) / 12) if octaves_apart else 0
                if (shift != 0 or not octaves_apart) and abs(e - r - shift) <= window:
                    return True
        return False

    def distance(ref_ids: np.ndarray, est_ids: np.ndarray) -> np.ndarray:
        hits = [[within(ests[j], refs[i], octaves_apart=False) for j in est_ids] for i in ref_ids]
        return np.where(hits, 0.0, np.inf)

    matching: list[tuple[int, int]] = []
    if refs and ests:
        matching = mir_eval.util.match_events(
            np.arange(len(refs)), np.arange(len(ests)), window, distance=distance
        )
    matched_ests = {j for _, j in matching}
    wrong = [est for j, est in enumerate(ests) if j not in matched_ests]
    octave = sum(any(within(est, ref, octaves_apart=True) for ref in refs) for est in wrong)
    return Score(
        matched=len(matching),
        missed=len(refs) - len(matching),
        octave=octave,
        extra=len(wrong) - octave,
    )
