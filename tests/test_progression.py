"""Strum progressions: several strums with a time for each, with exact ground truth."""

import numpy as np
import pytest

from chordp.synth.chord import ChordConfig
from chordp.synth.progression import (
    ProgressionConfig,
    Strum,
    progression_truth_from_json,
    progression_truth_to_json,
    render_progression,
)

SR = 22_050
E_MAJOR = ((0, 0), (1, 2), (2, 2), (3, 1), (4, 0), (5, 0))


def two_strums(synth: str = "additive") -> ProgressionConfig:
    return ProgressionConfig(
        (
            Strum(0.1, ChordConfig(E_MAJOR, synth=synth, duration=0.5)),  # type: ignore[arg-type]
            Strum(0.7, ChordConfig(((1, 3),), synth=synth, duration=0.4)),  # type: ignore[arg-type]
        )
    )


@pytest.mark.parametrize("synth", ["additive", "karplus-strong"])
def test_same_config_and_seed_is_bit_identical(synth: str) -> None:
    y1, t1 = render_progression(two_strums(synth), sr=SR, seed=7)
    y2, t2 = render_progression(two_strums(synth), sr=SR, seed=7)
    y3, _ = render_progression(two_strums(synth), sr=SR, seed=8)
    assert y1.tobytes() == y2.tobytes()
    assert t1 == t2
    assert y1.tobytes() != y3.tobytes()


def test_truth_has_one_entry_per_strum_with_clip_times() -> None:
    _, truth = render_progression(two_strums(), sr=SR, seed=0)
    assert [(s.onset_s, s.end_s) for s in truth] == [(0.1, 0.6), (0.7, pytest.approx(1.1))]
    assert [n.midi for n in truth[0].notes] == [40, 47, 52, 56, 59, 64]  # E2 B2 E3 G#3 B3 E4
    assert [n.onset_s for n in truth[0].notes] == pytest.approx([0.1 + 0.02 * k for k in range(6)])
    assert [(n.midi, n.onset_s) for n in truth[1].notes] == [(48, 0.7)]  # C3


def test_the_clip_is_silent_between_strums() -> None:
    y, _ = render_progression(two_strums(), sr=SR, seed=0)
    assert len(y) == round(1.1 * SR)
    assert not np.any(y[: round(0.1 * SR)])
    assert not np.any(y[round(0.6 * SR) : round(0.7 * SR)])
    assert np.max(np.abs(y[round(0.7 * SR) :])) == pytest.approx(0.9, abs=0.01)


def test_the_next_strum_stops_the_strings_of_the_previous_one() -> None:
    long = ChordConfig(E_MAJOR, duration=2.0)
    second = Strum(0.5, ChordConfig(((1, 3),), duration=0.3))
    y, truth = render_progression(ProgressionConfig((Strum(0.0, long), second)), sr=SR, seed=0)
    assert truth[0].end_s == 0.5
    assert len(y) == round(0.8 * SR)  # nothing of the first strum's 2 s rings on
    assert y[round(0.5 * SR) - 1] == 0.0  # faded out, so the cut does not click
    assert truth[1].notes[0].midi == 48


def test_ground_truth_round_trips_through_json() -> None:
    _, truth = render_progression(two_strums(), sr=SR, seed=0)
    assert progression_truth_from_json(progression_truth_to_json(truth)) == truth


def test_json_of_another_schema_version_is_rejected() -> None:
    with pytest.raises(ValueError, match="schema_version"):
        progression_truth_from_json('{"schema_version": 99, "strums": []}')


@pytest.mark.parametrize(
    ("strums", "message"),
    [
        ((), "empty"),
        (((-0.1, 0.5),), "negative"),
        (((0.5, 0.5), (0.5, 0.5)), "increas"),
        # The sixth string would start at 0.1 s, when the next strum has already begun.
        (((0.0, 0.5), (0.05, 0.5)), "after the strum ends"),
    ],
)
def test_invalid_progressions_are_rejected(
    strums: tuple[tuple[float, float], ...], message: str
) -> None:
    config = ProgressionConfig(tuple(Strum(t, ChordConfig(E_MAJOR, duration=d)) for t, d in strums))
    with pytest.raises(ValueError, match=message):
        render_progression(config, sr=SR, seed=0)
