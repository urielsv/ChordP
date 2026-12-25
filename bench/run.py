"""Run a note estimator on the clips and format the scores as a table."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from bench.clips import SAMPLE_RATE, Clip
from bench.score import DEFAULT_TOLERANCE_CENTS, Score, score_strum
from chordp.synth.progression import render_progression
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


def evaluate(
    estimator: Estimator,
    clips: Sequence[Clip],
    *,
    tolerance_cents: float = DEFAULT_TOLERANCE_CENTS,
) -> tuple[ClipResult, ...]:
    """Score the estimator on every strum, cut at its true onset and end."""
    results: list[ClipResult] = []
    for clip in clips:
        y, truth = render_progression(clip.config, sr=SAMPLE_RATE, seed=clip.seed)
        total = Score()
        for strum in truth:
            segment = y[round(strum.onset_s * SAMPLE_RATE) : round(strum.end_s * SAMPLE_RATE)]
            estimates = estimator(segment.copy(), sr=SAMPLE_RATE)
            total += score_strum(strum.notes, estimates, tolerance_cents=tolerance_cents)
        results.append(ClipResult(clip, len(truth), total))
    return tuple(results)


def _row(category: str, synth: str, results: Sequence[ClipResult]) -> str:
    score = sum((r.score for r in results), Score())
    return (
        f"{category:<13} {synth:<15} {sum(r.strums for r in results):>6} "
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
