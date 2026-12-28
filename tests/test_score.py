"""The scorer: each strum is a set of pitches, octave included, compared within a tolerance."""

import pytest

from bench.score import Score, compare_strum, score_strum
from chordp.synth.chord import ChordConfig, NoteTruth, plan_notes

# E2 B2 E3 G#3 B3 E4, with equal-temperament frequencies from a published note table.
E_MAJOR = ((0, 0), (1, 2), (2, 2), (3, 1), (4, 0), (5, 0))
E_MAJOR_HZ = [82.407, 123.471, 164.814, 207.652, 246.942, 329.628]


def notes(*positions: tuple[int, int], detune: float = 0.0) -> tuple[NoteTruth, ...]:
    return plan_notes(ChordConfig(positions, detune_cents=(detune,) * 6))


def cents(f: float, c: float) -> float:
    return f * 2.0 ** (c / 1200.0)


def test_a_perfect_estimator_matches_every_note() -> None:
    score = score_strum(notes(*E_MAJOR), E_MAJOR_HZ)
    assert score == Score(matched=6, missed=0, octave=0, extra=0)
    assert (score.recall, score.precision) == (1.0, 1.0)


def test_an_estimator_that_returns_nothing_misses_every_note() -> None:
    score = score_strum(notes(*E_MAJOR), [])
    assert score == Score(matched=0, missed=6, octave=0, extra=0)
    assert (score.recall, score.precision) == (0.0, 0.0)


def test_an_extra_note_lowers_only_the_precision() -> None:
    score = score_strum(notes(*E_MAJOR), [*E_MAJOR_HZ, 440.0])  # A4 is not in E major
    assert score == Score(matched=6, missed=0, octave=0, extra=1)
    assert score.recall == 1.0
    assert score.precision == pytest.approx(6 / 7)


@pytest.mark.parametrize("estimate", [164.814, 41.203, 329.628])  # E3, E1, E4 for a true E2
def test_a_note_an_octave_off_is_an_octave_error(estimate: float) -> None:
    assert score_strum(notes((0, 0)), [estimate]) == Score(matched=0, missed=1, octave=1, extra=0)


def test_an_extra_note_an_octave_above_a_found_one_is_an_octave_error() -> None:
    score = score_strum(notes((0, 0)), [82.407, 164.814])
    assert score == Score(matched=1, missed=0, octave=1, extra=0)


@pytest.mark.parametrize(("error", "matched"), [(49.0, 1), (-49.0, 1), (51.0, 0), (-51.0, 0)])
def test_the_default_tolerance_is_50_cents(error: float, matched: int) -> None:
    assert score_strum(notes((0, 0)), [cents(82.407, error)]).matched == matched


def test_the_tolerance_is_configurable() -> None:
    estimate = [cents(82.407, 20.0)]
    assert score_strum(notes((0, 0)), estimate, tolerance_cents=25.0).matched == 1
    assert score_strum(notes((0, 0)), estimate, tolerance_cents=10.0).matched == 0


def test_the_tolerance_is_around_the_true_frequency_of_a_detuned_string() -> None:
    truth = notes((0, 0), detune=40.0)
    assert score_strum(truth, [cents(82.407, 80.0)]).matched == 1
    assert score_strum(truth, [cents(82.407, -20.0)]).matched == 0


def test_an_octave_error_uses_the_same_tolerance() -> None:
    assert score_strum(notes((0, 0)), [cents(164.814, 49.0)]).octave == 1
    assert score_strum(notes((0, 0)), [cents(164.814, 51.0)]).extra == 1


def test_two_strings_with_the_same_pitch_count_once() -> None:
    unison = notes((0, 5), (1, 0))  # A2 twice
    assert score_strum(unison, [110.0]) == Score(matched=1, missed=0, octave=0, extra=0)
    assert score_strum(unison, [110.0, 110.0]) == Score(matched=1, missed=0, octave=0, extra=0)


def test_either_string_of_a_detuned_unison_can_be_matched() -> None:
    unison = plan_notes(ChordConfig(((0, 5), (1, 0)), detune_cents=(-20.0, 20.0, 0, 0, 0, 0)))
    for error in (-25.0, 25.0):
        assert score_strum(unison, [cents(110.0, error)], tolerance_cents=10.0).matched == 1


def test_scores_add_up_over_strums() -> None:
    total = Score(1, 2, 3, 4) + Score(5, 0, 0, 0)
    assert total == Score(6, 2, 3, 4)
    assert total.recall == pytest.approx(6 / 8)
    assert total.precision == pytest.approx(6 / 13)


@pytest.mark.parametrize("bad", [0.0, -110.0, float("nan"), float("inf")])
def test_an_estimate_that_is_not_a_frequency_is_rejected(bad: float) -> None:
    with pytest.raises(ValueError, match="frequenc"):
        score_strum(notes((0, 0)), [bad])


def test_the_tolerance_must_be_positive() -> None:
    with pytest.raises(ValueError, match="tolerance"):
        score_strum(notes((0, 0)), [], tolerance_cents=0.0)


def test_a_wrong_estimate_cannot_hide_behind_a_right_one_of_the_same_nearest_note() -> None:
    truth = notes((0, 0), detune=-30.0)
    true_hz = cents(82.407, -30.0)
    score = score_strum(truth, [true_hz, cents(true_hz, 75.0)])
    assert score == Score(matched=1, missed=0, octave=0, extra=1)


@pytest.mark.parametrize("error", [15.0, 30.0])  # 30 cents crosses into the next nearest note
def test_a_duplicate_within_tolerance_is_dropped_whatever_its_nearest_note(error: float) -> None:
    truth = notes((0, 0), detune=30.0)
    true_hz = cents(82.407, 30.0)
    score = score_strum(truth, [true_hz, cents(true_hz, error)])
    assert score == Score(matched=1, missed=0, octave=0, extra=0)


def test_two_estimates_of_the_same_wrong_pitch_count_once() -> None:
    assert score_strum(notes((0, 0)), [440.0, cents(440.0, 10.0)]).extra == 1


@pytest.mark.parametrize("error", [50.0, -50.0])
def test_both_edges_of_the_tolerance_are_inclusive(error: float) -> None:
    (e2,) = notes((0, 0))
    assert score_strum((e2,), [cents(e2.f0_hz, error)]).matched == 1
    for octaves in (-1200.0, 1200.0):
        assert score_strum((e2,), [cents(e2.f0_hz, octaves + error)]).octave == 1


@pytest.mark.parametrize("error", [-30.0, 12.0])
def test_the_cents_of_a_match_are_positive_when_the_estimate_is_sharp(error: float) -> None:
    (match,) = compare_strum(notes((0, 0)), [cents(82.407, error)]).pitches
    assert match.cents == pytest.approx(error, abs=0.1)
