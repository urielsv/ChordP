"""The bench: a seeded set of clips, and one command that scores an estimator on them."""

import sys
import types
from collections.abc import Sequence

import numpy as np
import pytest

from bench.__main__ import main
from bench.clips import BENCH_SEED, SAMPLE_RATE, Clip, bench_clips
from bench.run import ClipResult, evaluate, format_table
from bench.score import Score
from chordp.synth.chord import ChordConfig
from chordp.synth.progression import (
    ProgressionConfig,
    Strum,
    plan_progression,
    render_progression,
)
from chordp.synth.signals import Signal

CATEGORIES = {"open chords", "barre chords", "single notes", "octave pairs", "detuned"}
SYNTHS = {"additive", "karplus-strong"}


def test_the_clips_cover_every_category_with_both_synths() -> None:
    assert {(c.category, c.synth) for c in bench_clips()} == {
        (category, synth) for category in CATEGORIES for synth in SYNTHS
    }


def test_the_clips_depend_only_on_the_seed() -> None:
    assert bench_clips() == bench_clips(BENCH_SEED)
    assert bench_clips(1) != bench_clips(2)


def pitches(clip: Clip) -> list[list[int]]:
    return [sorted({n.midi for n in s.notes}) for s in plan_progression(clip.config)]


def test_the_categories_contain_what_they_are_named_after() -> None:
    for clip in bench_clips():
        strums = pitches(clip)
        cents = [n.cents_offset for s in plan_progression(clip.config) for n in s.notes]
        assert all(c != 0.0 for c in cents) == (clip.category == "detuned")
        if clip.category == "single notes":
            assert all(len(s) == 1 for s in strums)
        if clip.category == "octave pairs":
            assert all(len(s) == 2 and s[1] - s[0] == 12 for s in strums)


SMALL = Clip(
    "tiny",
    "single notes",
    "additive",
    ProgressionConfig(
        (
            Strum(0.0, ChordConfig(((1, 0),), duration=0.3)),  # A2
            Strum(0.3, ChordConfig(((1, 3),), duration=0.3)),  # C3
        )
    ),
    seed=5,
)


def test_the_estimator_gets_the_audio_of_each_strum() -> None:
    heard: list[Signal] = []

    def always_a2(segment: Signal, *, sr: int) -> Sequence[float]:
        assert sr == SAMPLE_RATE
        heard.append(segment)
        return [110.0]

    results = evaluate(always_a2, [SMALL])
    clip_audio, _ = render_progression(SMALL.config, sr=SAMPLE_RATE, seed=SMALL.seed)
    np.testing.assert_array_equal(np.concatenate(heard), clip_audio)
    assert [r.score for r in results] == [Score(matched=1, missed=1, extra=1)]
    assert results[0].strums == 2


def test_the_table_has_a_row_per_category_and_synth_and_a_total() -> None:
    table = format_table(evaluate(lambda segment, *, sr: [110.0], [SMALL]))
    header, *rows = table.splitlines()
    names = "category, synth, strums, pitches, matched, missed, octave, extra, recall, precision"
    assert header.split() == names.split(", ")
    # One of the two notes is found, and the other estimate is wrong.
    assert rows[0].split()[-8:] == ["2", "2", "1", "1", "0", "1", "50.0%", "50.0%"]
    assert rows[-1].split()[0] == "total"
    assert rows[-1].split()[-8:] == rows[0].split()[-8:]


def test_one_command_prints_the_table(capsys: pytest.CaptureFixture[str]) -> None:
    main(["bench.estimators:silent", "--tolerance-cents", "30"])
    out = capsys.readouterr().out
    total = out.splitlines()[-1].split()
    assert total[0] == "total"
    assert total[-2:] == ["0.0%", "0.0%"]
    assert "30 cents" in out


ONE_NOTE = Clip(
    "one",
    "single notes",
    "additive",
    ProgressionConfig((Strum(0.0, ChordConfig(((1, 0),), duration=0.2)),)),  # A2
    seed=0,
)


def forty_cents_sharp(segment: Signal, *, sr: int) -> Sequence[float]:
    return [110.0 * 2.0 ** (40.0 / 1200.0)]


@pytest.mark.parametrize(("tolerance", "matched"), [(50.0, 1), (30.0, 0)])
def test_the_tolerance_reaches_the_scorer(tolerance: float, matched: int) -> None:
    (result,) = evaluate(forty_cents_sharp, [ONE_NOTE], tolerance_cents=tolerance)
    assert result.score.matched == matched


@pytest.mark.parametrize(("tolerance", "recall"), [("50", "100.0%"), ("30", "0.0%")])
def test_the_command_passes_the_tolerance_on(
    tolerance: str,
    recall: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    module = types.ModuleType("sharp_estimators")
    module.__dict__["sharp"] = forty_cents_sharp
    monkeypatch.setitem(sys.modules, "sharp_estimators", module)
    monkeypatch.setattr("bench.__main__.bench_clips", lambda seed: [ONE_NOTE])
    main(["sharp_estimators:sharp", "--tolerance-cents", tolerance])
    assert capsys.readouterr().out.splitlines()[-1].split()[-2] == recall


def test_the_summary_rows_add_the_counts_before_dividing() -> None:
    results = [
        ClipResult(SMALL, 2, Score(matched=1, missed=0, octave=0, extra=0)),
        ClipResult(ONE_NOTE, 1, Score(matched=1, missed=8, octave=2, extra=1)),
    ]
    rows = [line.split() for line in format_table(results).splitlines()]
    summed = ["3", "10", "2", "8", "2", "1", "20.0%", "40.0%"]
    assert rows[-2][:2] == ["all", "additive"]
    assert rows[-2][-8:] == summed
    assert rows[-1][-8:] == summed
