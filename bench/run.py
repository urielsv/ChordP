"""Run a note estimator on the clips and format the scores as a table."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from bench.clips import SAMPLE_RATE, Clip
from bench.score import DEFAULT_TOLERANCE_CENTS, Score, score_strum
from chordp.synth.progression import StrumTruth, render_progression
from chordp.synth.signals import Signal


class Estimator(Protocol):
    """Audio of one strum in, the frequencies (Hz) of its notes out."""

    def __call__(self, segment: Signal, *, sr: int) -> Sequence[float]: ...


@dataclass(frozen=True)
class ClipResult:
    """The score of one clip, summed over its strums."""

    clip: Clip
    strums: int
    score: Score


@dataclass(frozen=True)
class StrumResult:
    """The score of one strum."""

    clip: Clip
    truth: StrumTruth
    score: Score

    @property
    def pitches(self) -> int:
        """Different pitches: two strings in unison count once."""
        return len({n.midi for n in self.truth.notes})

    @property
    def has_octave(self) -> bool:
        """Whether two of the pitches are one or more octaves apart."""
        midi = {n.midi for n in self.truth.notes}
        return len({m % 12 for m in midi}) < len(midi)


def evaluate_strums(
    estimator: Estimator,
    clips: Sequence[Clip],
    *,
    tolerance_cents: float = DEFAULT_TOLERANCE_CENTS,
) -> tuple[StrumResult, ...]:
    """Score the estimator on every strum, cut at its true onset and end."""
    results: list[StrumResult] = []
    for clip in clips:
        y, truth = render_progression(clip.config, sr=SAMPLE_RATE, seed=clip.seed)
        for strum in truth:
            segment = y[round(strum.onset_s * SAMPLE_RATE) : round(strum.end_s * SAMPLE_RATE)]
            estimates = estimator(segment.copy(), sr=SAMPLE_RATE)
            score = score_strum(strum.notes, estimates, tolerance_cents=tolerance_cents)
            results.append(StrumResult(clip, strum, score))
    return tuple(results)


def by_clip(results: Sequence[StrumResult]) -> tuple[ClipResult, ...]:
    """The scores of each clip's strums added up."""
    groups: dict[Clip, list[Score]] = {}
    for r in results:
        groups.setdefault(r.clip, []).append(r.score)
    return tuple(ClipResult(c, len(scores), sum(scores, Score())) for c, scores in groups.items())


def evaluate(
    estimator: Estimator,
    clips: Sequence[Clip],
    *,
    tolerance_cents: float = DEFAULT_TOLERANCE_CENTS,
) -> tuple[ClipResult, ...]:
    """The score of the estimator on each clip."""
    return by_clip(evaluate_strums(estimator, clips, tolerance_cents=tolerance_cents))


def _row(category: str, synth: str, results: Sequence[ClipResult]) -> str:
    score = sum((r.score for r in results), Score())
    strums = sum(r.strums for r in results)
    return f"{category:<13} {synth:<15} {strums:>6} {_counts(score)}"


def _counts(score: Score) -> str:
    return (
        f"{score.matched + score.missed:>7} {score.matched:>7} {score.missed:>6} "
        f"{score.octave:>6} {score.extra:>5} {score.recall:>6.1%} {score.precision:>9.1%}"
    )


def format_table(results: Sequence[ClipResult]) -> str:
    """One row per clip, one per synth and a total. Ratios come from the summed counts."""
    lines = [
        f"{'category':<13} {'synth':<15} strums pitches matched missed octave extra "
        "recall precision"
    ]
    lines += [_row(r.clip.category, r.clip.synth, [r]) for r in results]
    for synth in sorted({r.clip.synth for r in results}):
        lines.append(_row("all", synth, [r for r in results if r.clip.synth == synth]))
    lines.append(_row("total", "", results))
    return "\n".join(lines)


def format_size_table(results: Sequence[StrumResult]) -> str:
    """One row per number of pitches, with or without an octave among them, and synth."""
    lines = [
        f"{'notes':<5} {'octave':<6} {'synth':<15} strums pitches matched missed octave extra "
        "recall precision"
    ]
    groups: dict[tuple[int, bool, str], list[Score]] = {}
    for r in results:
        groups.setdefault((r.pitches, r.has_octave, r.clip.synth), []).append(r.score)
    for (pitches, has_octave, synth), scores in sorted(groups.items()):
        counts = _counts(sum(scores, Score()))
        octave = "yes" if has_octave else "no"
        lines.append(f"{pitches:<5} {octave:<6} {synth:<15} {len(scores):>6} {counts}")
    return "\n".join(lines)
