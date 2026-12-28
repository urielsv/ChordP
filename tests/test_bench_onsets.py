"""The onset bench: each strum's first note is the true onset, scored within a window."""

from collections.abc import Sequence

import mir_eval
import numpy as np
import pytest

from bench.clips import SAMPLE_RATE, Clip
from bench.onsets import (
    DEFAULT_WINDOW_S,
    OnsetScore,
    evaluate_onsets,
    format_onset_table,
    main,
    score_onsets,
)
from chordp.synth.chord import ChordConfig
from chordp.synth.progression import ProgressionConfig, Strum, render_progression
from chordp.synth.signals import Signal

TWO_STRUMS = Clip(
    "two strums",
    "open chords",
    "additive",
    ProgressionConfig(
        (
            Strum(0.0, ChordConfig(((1, 0), (2, 2)), duration=0.5)),
            Strum(0.5, ChordConfig(((1, 3),), duration=0.5)),
        )
    ),
    seed=5,
)


def test_the_window_is_50_ms() -> None:
    assert DEFAULT_WINDOW_S == 0.05


def test_score_worked_by_hand() -> None:
    # 1.03 matches 1.0 (+30 ms) and 1.96 matches 2.0 (-40 ms); 3.0 has nothing within 50 ms,
    # and 2.5 is an extra onset.
    score = score_onsets([1.0, 2.0, 3.0], [1.03, 1.96, 2.5])
    assert (score.matched, score.missed, score.extra) == (2, 1, 1)
    np.testing.assert_allclose(score.errors_s, [0.03, -0.04])
    assert score.recall == pytest.approx(2 / 3)
    assert score.precision == pytest.approx(2 / 3)


@pytest.mark.parametrize("seed", range(10))
def test_recall_and_precision_are_mir_eval_s(seed: int) -> None:
    rng = np.random.default_rng(seed)
    ref = np.sort(rng.uniform(0, 10, 12))
    est = np.sort(rng.uniform(0, 10, 9))
    score = score_onsets(ref, est)
    f, precision, recall = mir_eval.onset.f_measure(ref, est, window=DEFAULT_WINDOW_S)
    assert (score.precision, score.recall, score.f_measure) == pytest.approx((precision, recall, f))


def test_scores_add_up_and_the_errors_are_summarized() -> None:
    total = OnsetScore(1, 0, 0, (0.01,)) + OnsetScore(2, 1, 3, (-0.02, 0.04))
    assert total == OnsetScore(3, 1, 3, (0.01, -0.02, 0.04))
    assert total.mean_error_s == pytest.approx(0.01)
    assert total.median_error_s == pytest.approx(0.01)
    assert total.max_abs_error_s == pytest.approx(0.04)
    assert np.isnan(OnsetScore().mean_error_s)
    assert (OnsetScore().recall, OnsetScore().precision) == (0.0, 0.0)


def test_the_detector_gets_the_whole_clip_and_is_scored_on_the_first_notes() -> None:
    heard: list[Signal] = []

    def late_by_20_ms(y: Signal, *, sr: int) -> Sequence[float]:
        assert sr == SAMPLE_RATE
        heard.append(y)
        return [0.02, 0.52, 0.9]

    (result,) = evaluate_onsets(late_by_20_ms, [TWO_STRUMS])
    clip_audio, truth = render_progression(TWO_STRUMS.config, sr=SAMPLE_RATE, seed=5)
    np.testing.assert_array_equal(heard[0], clip_audio)
    assert [s.onset_s for s in truth] == [0.0, 0.5]
    assert result.clip == TWO_STRUMS
    assert (result.score.matched, result.score.missed, result.score.extra) == (2, 0, 1)
    np.testing.assert_allclose(result.score.errors_s, [0.02, 0.02])


def test_the_table_has_a_row_per_clip_and_synth_and_a_total() -> None:
    table = format_onset_table(evaluate_onsets(lambda y, *, sr: [0.02, 0.52], [TWO_STRUMS]))
    header, *rows = table.splitlines()
    assert header.split() == [
        "category",
        "synth",
        "strums",
        "matched",
        "missed",
        "extra",
        "recall",
        "precision",
        "F",
        "mean_ms",
        "median_ms",
        "max_abs_ms",
    ]
    assert rows[0].split()[-10:] == [
        "2", "2", "0", "0", "100.0%", "100.0%", "100.0%", "20.0", "20.0", "20.0"
    ]  # fmt: skip
    assert rows[-1].split()[0] == "total"


def test_one_command_prints_the_table(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("bench.onsets.bench_clips", lambda seed: [TWO_STRUMS])
    main(["bench.detectors:spectral_flux_onsets", "--seed", "3", "--window-ms", "30"])
    out = capsys.readouterr().out
    assert out.splitlines()[0] == "seed 3, window ±30 ms"
    assert out.splitlines()[-1].split()[0] == "total"
