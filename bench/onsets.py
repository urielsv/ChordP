"""Score an onset detector on the bench clips: `uv run python -m bench.onsets module:function`.

A clip's true onsets are the times of its strums, which are the onsets of their first notes. An
estimate matches a true onset within the window (±50 ms by default, as in MIREX), and
`mir_eval.util.match_events` finds the largest one-to-one matching, as `mir_eval.onset` does.
The timing error of a match is estimate minus truth: a constant bias shows up as its mean.
"""

import argparse
import importlib
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import mir_eval
import numpy as np
import numpy.typing as npt

from bench.clips import BENCH_SEED, SAMPLE_RATE, Clip, bench_clips
from chordp.synth.progression import render_progression
from chordp.synth.signals import Signal

DEFAULT_WINDOW_S = 0.05


class OnsetDetector(Protocol):
    """The audio of a whole clip in, its onset times (s) out."""

    def __call__(self, y: Signal, *, sr: int) -> Sequence[float]: ...


@dataclass(frozen=True)
class OnsetScore:
    """Counts of onsets and the timing errors (s) of the matched ones. Scores add up."""

    matched: int = 0
    missed: int = 0
    extra: int = 0
    errors_s: tuple[float, ...] = ()

    def __add__(self, other: "OnsetScore") -> "OnsetScore":
        return OnsetScore(
            self.matched + other.matched,
            self.missed + other.missed,
            self.extra + other.extra,
            self.errors_s + other.errors_s,
        )

    @property
    def recall(self) -> float:
        total = self.matched + self.missed
        return self.matched / total if total else 0.0

    @property
    def precision(self) -> float:
        total = self.matched + self.extra
        return self.matched / total if total else 0.0

    @property
    def f_measure(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    @property
    def mean_error_s(self) -> float:
        return statistics.fmean(self.errors_s) if self.errors_s else float("nan")

    @property
    def median_error_s(self) -> float:
        return statistics.median(self.errors_s) if self.errors_s else float("nan")

    @property
    def max_abs_error_s(self) -> float:
        return max(map(abs, self.errors_s)) if self.errors_s else float("nan")


def score_onsets(
    reference_s: npt.ArrayLike, estimated_s: npt.ArrayLike, window_s: float = DEFAULT_WINDOW_S
) -> OnsetScore:
    """Match estimated onsets to true ones within `window_s` seconds, one to one."""
    ref = np.sort(np.asarray(reference_s, dtype=np.float64))
    est = np.sort(np.asarray(estimated_s, dtype=np.float64))
    pairs = mir_eval.util.match_events(ref, est, window_s) if len(ref) and len(est) else []
    errors = tuple(float(est[j] - ref[i]) for i, j in sorted(pairs))
    return OnsetScore(len(pairs), len(ref) - len(pairs), len(est) - len(pairs), errors)


@dataclass(frozen=True)
class ClipOnsets:
    clip: Clip
    score: OnsetScore


def evaluate_onsets(
    detector: OnsetDetector, clips: Sequence[Clip], *, window_s: float = DEFAULT_WINDOW_S
) -> tuple[ClipOnsets, ...]:
    """Run the detector on every clip and score it against the strum times."""
    results: list[ClipOnsets] = []
    for clip in clips:
        y, truth = render_progression(clip.config, sr=SAMPLE_RATE, seed=clip.seed)
        found = detector(y, sr=SAMPLE_RATE)
        results.append(ClipOnsets(clip, score_onsets([s.onset_s for s in truth], found, window_s)))
    return tuple(results)


def _row(category: str, synth: str, score: OnsetScore) -> str:
    def ms(seconds: float) -> str:
        return f"{1000 * seconds:.1f}"

    return (
        f"{category:<13} {synth:<15} {score.matched + score.missed:>6} {score.matched:>7} "
        f"{score.missed:>6} {score.extra:>5} {score.recall:>6.1%} {score.precision:>9.1%} "
        f"{score.f_measure:>6.1%} {ms(score.mean_error_s):>7} {ms(score.median_error_s):>9} "
        f"{ms(score.max_abs_error_s):>10}"
    )


def format_onset_table(results: Sequence[ClipOnsets]) -> str:
    """One row per clip, one per synth and a total. Ratios and errors come from the sums."""
    lines = [
        f"{'category':<13} {'synth':<15} strums matched missed extra recall precision      F "
        "mean_ms median_ms max_abs_ms"
    ]
    lines += [_row(r.clip.category, r.clip.synth, r.score) for r in results]
    for synth in sorted({r.clip.synth for r in results}):
        score = sum((r.score for r in results if r.clip.synth == synth), OnsetScore())
        lines.append(_row("all", synth, score))
    lines.append(_row("total", "", sum((r.score for r in results), OnsetScore())))
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m bench.onsets", description=__doc__)
    parser.add_argument(
        "detector",
        help="module:function, e.g. bench.detectors:spectral_flux_onsets",
    )
    parser.add_argument("--window-ms", type=float, default=1000 * DEFAULT_WINDOW_S)
    parser.add_argument("--seed", type=int, default=BENCH_SEED, help="seed of the clip set")
    args = parser.parse_args(argv)
    module, separator, name = args.detector.partition(":")
    if not separator:
        parser.error("the detector must be given as module:function")
    detector = getattr(importlib.import_module(module), name)
    window_s = args.window_ms / 1000
    results = evaluate_onsets(detector, bench_clips(args.seed), window_s=window_s)
    print(f"seed {args.seed}, window ±{args.window_ms:g} ms")
    print(format_onset_table(results))


if __name__ == "__main__":
    main()
