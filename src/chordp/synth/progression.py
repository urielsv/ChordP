"""Strum progressions: several strums with a time for each, and their exact ground truth.

A strum is rendered by `render_chord` and placed at its time. It rings for the `duration` of its
chord config, or until the next strum, which stops the strings. A strum that another one follows
ends in a short fade, so that it does not click. So each strum's notes are the only ones sounding
between its onset and end.
"""

import itertools
import json
import math
from dataclasses import asdict, dataclass, replace

import numpy as np

from chordp.synth.chord import ChordConfig, NoteTruth, plan_notes, render_chord
from chordp.synth.signals import Signal, num_samples

SCHEMA_VERSION = 1
FADE_S = 0.005


@dataclass(frozen=True)
class Strum:
    """A chord strummed `time_s` seconds after the start of the clip."""

    time_s: float
    chord: ChordConfig


@dataclass(frozen=True)
class ProgressionConfig:
    """Everything that defines a progression except the seed. Strums are in time order."""

    strums: tuple[Strum, ...]


@dataclass(frozen=True)
class StrumTruth:
    """One strum: it sounds from `onset_s` (its first note) to `end_s`.

    The `onset_s` of each note is measured from the start of the clip.
    """

    onset_s: float
    end_s: float
    notes: tuple[NoteTruth, ...]


def plan_progression(config: ProgressionConfig) -> tuple[StrumTruth, ...]:
    """The ground truth of a progression. It needs no seed and renders no audio."""
    strums = config.strums
    if not strums:
        raise ValueError("strums must not be empty")
    for strum in strums:
        if not math.isfinite(strum.time_s):
            raise ValueError(f"a strum time must be finite, got {strum.time_s}")
        duration = strum.chord.duration
        if not (math.isfinite(duration) and duration > 0.0):
            raise ValueError(f"a strum's duration must be finite and positive, got {duration}")
    if strums[0].time_s < 0.0:
        raise ValueError(f"a strum time must not be negative, got {strums[0].time_s}")
    times = [s.time_s for s in strums]
    if any(b <= a for a, b in itertools.pairwise(times)):
        raise ValueError(f"strum times must be increasing, got {times}")
    truth: list[StrumTruth] = []
    for strum, next_time in zip(strums, [*times[1:], np.inf], strict=True):
        notes = plan_notes(strum.chord)
        end = float(min(strum.time_s + strum.chord.duration, next_time))
        notes = tuple(replace(n, onset_s=strum.time_s + n.onset_s) for n in notes)
        if notes[-1].onset_s >= end:
            raise ValueError(
                f"the strum at {strum.time_s} s has a note that starts after the strum ends"
            )
        truth.append(StrumTruth(strum.time_s, end, notes))
    return tuple(truth)


def render_progression(
    config: ProgressionConfig, *, sr: int, seed: int
) -> tuple[Signal, tuple[StrumTruth, ...]]:
    """Render a progression. The same (config, sr, seed) gives the same samples bit for bit.

    The clip ends with the last strum, and each strum peaks at 0.9 as in `render_chord`.
    """
    truth = plan_progression(config)
    y = np.zeros(num_samples(sr, truth[-1].end_s), dtype=np.float64)
    for index, (strum, entry) in enumerate(zip(config.strums, truth, strict=True)):
        # A stream per strum, so that identical strums do not repeat the same noise.
        strum_seed = int(np.random.SeedSequence([seed, index]).generate_state(1)[0])
        voice, _ = render_chord(strum.chord, sr=sr, seed=strum_seed)
        start = round(entry.onset_s * sr)
        stop = min(round(entry.end_s * sr), start + len(voice), len(y))
        voice = voice[: stop - start]
        if index < len(truth) - 1:
            fade = min(num_samples(sr, FADE_S), len(voice))
            voice[len(voice) - fade :] *= np.linspace(1.0, 0.0, fade)
        y[start:stop] = voice
    return y, truth


def progression_truth_to_json(truth: tuple[StrumTruth, ...]) -> str:
    """Serialize ground truth: {"schema_version": 1, "strums": [{..., "notes": [...]}, ...]}."""
    return json.dumps({"schema_version": SCHEMA_VERSION, "strums": [asdict(s) for s in truth]})


def progression_truth_from_json(text: str) -> tuple[StrumTruth, ...]:
    """Inverse of `progression_truth_to_json`. Raises ValueError on another schema version."""
    data = json.loads(text)
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"unsupported schema_version {data.get('schema_version')!r}")
    return tuple(
        StrumTruth(s["onset_s"], s["end_s"], tuple(NoteTruth(**n) for n in s["notes"]))
        for s in data["strums"]
    )
