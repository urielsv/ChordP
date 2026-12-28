"""Score the pitches an estimator reports for one strum against the ground truth.

A strum is a set of pitches, octave included. A truth pitch is one equal-tempered note with the
true frequencies (`f0_hz`) of the strings that play it, so two strings of the same pitch count
once. An estimate matches a pitch if it is within the tolerance of one of its strings, and
`mir_eval.util.match_events` finds the largest one-to-one matching, as `mir_eval.multipitch` does.

Each estimate is matched on its own. An unmatched estimate within the tolerance of a matched
pitch is a duplicate and is dropped. Of the rest, those within the tolerance of each other count
once. Each is an octave error if it is within the tolerance of a true string moved by one or more
octaves, and an extra note otherwise.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import mir_eval
import numpy as np

from chordp.synth.chord import NoteTruth

DEFAULT_TOLERANCE_CENTS = 50.0
ROUNDING_SEMITONES = 1e-9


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


@dataclass(frozen=True)
class PitchMatch:
    """A true pitch and the estimate that found it, or None if it was missed."""

    midi: int
    estimate_hz: float | None
    cents: float  # from the nearest string of that pitch; 0 when missed


@dataclass(frozen=True)
class Comparison:
    """What became of every true pitch and of every wrong estimate."""

    pitches: tuple[PitchMatch, ...]  # by pitch
    octave_hz: tuple[float, ...]  # wrong, a true note moved by octaves
    extra_hz: tuple[float, ...]  # wrong, nothing like it was played

    @property
    def score(self) -> Score:
        matched = sum(p.estimate_hz is not None for p in self.pitches)
        missed = len(self.pitches) - matched
        return Score(matched, missed, len(self.octave_hz), len(self.extra_hz))


def score_strum(
    truth: Sequence[NoteTruth],
    estimates_hz: Sequence[float],
    *,
    tolerance_cents: float = DEFAULT_TOLERANCE_CENTS,
) -> Score:
    """Count what the estimated frequencies (Hz) of one strum got right and wrong."""
    return compare_strum(truth, estimates_hz, tolerance_cents=tolerance_cents).score


def compare_strum(
    truth: Sequence[NoteTruth],
    estimates_hz: Sequence[float],
    *,
    tolerance_cents: float = DEFAULT_TOLERANCE_CENTS,
) -> Comparison:
    """Compare the estimated frequencies (Hz) of one strum with its notes, one by one."""
    if not tolerance_cents > 0.0:
        raise ValueError(f"tolerance_cents must be positive, got {tolerance_cents}")
    estimates = np.asarray(estimates_hz, dtype=np.float64)
    if not np.all(np.isfinite(estimates) & (estimates > 0.0)):
        raise ValueError(f"estimates must be finite positive frequencies, got {estimates}")

    # One group per true pitch, holding the continuous MIDI values of its strings.
    groups: dict[int, list[float]] = {}
    for note in truth:
        groups.setdefault(note.midi, []).append(float(mir_eval.util.hz_to_midi(note.f0_hz)))
    groups = dict(sorted(groups.items()))
    refs = list(groups.values())
    hz = sorted(float(f) for f in estimates)
    ests = [float(midi) for midi in mir_eval.util.hz_to_midi(np.array(hz))]
    # In semitones. The margin makes a bound like -50 cents inclusive despite float rounding.
    window = tolerance_cents / 100.0 + ROUNDING_SEMITONES

    def within(est: float, ref: list[float]) -> bool:
        return any(abs(est - r) <= window for r in ref)

    def octave_off(est: float, ref: list[float]) -> bool:
        for r in ref:
            shift = 12 * round((est - r) / 12)
            if shift != 0 and abs(est - r - shift) <= window:
                return True
        return False

    def distance(ref_ids: np.ndarray, est_ids: np.ndarray) -> np.ndarray:
        hits = [[within(ests[j], refs[i]) for j in est_ids] for i in ref_ids]
        return np.where(hits, 0.0, np.inf)

    matching: list[tuple[int, int]] = []
    if refs and ests:
        matching = mir_eval.util.match_events(
            np.arange(len(refs)), np.arange(len(ests)), window, distance=distance
        )
    found = {i: j for i, j in matching}
    matched_ests = set(found.values())
    wrong: list[int] = []
    for j, est in enumerate(ests):
        if j in matched_ests or any(within(est, refs[i]) for i in found):
            continue
        if not within(est, [ests[k] for k in wrong]):
            wrong.append(j)
    is_octave = {j: any(octave_off(ests[j], ref) for ref in refs) for j in wrong}

    pitches: list[PitchMatch] = []
    for i, (midi, ref) in enumerate(groups.items()):
        if i in found:
            est = ests[found[i]]
            off = 100.0 * min((est - r for r in ref), key=abs)
            pitches.append(PitchMatch(midi, hz[found[i]], off))
        else:
            pitches.append(PitchMatch(midi, None, 0.0))
    return Comparison(
        tuple(pitches),
        octave_hz=tuple(hz[j] for j in wrong if is_octave[j]),
        extra_hz=tuple(hz[j] for j in wrong if not is_octave[j]),
    )
