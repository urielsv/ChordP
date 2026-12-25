"""Guitar synths: partials, determinism, ground truth, strum timing, detune and tuning accuracy.

Frequencies are measured with the long zero-padded FFT of chapter 07's `examples/measure.py`,
because our STFT does not exist yet.
"""

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from chordp.synth.additive import additive_string
from chordp.synth.chord import (
    ChordConfig,
    NoteTruth,
    plan_notes,
    render_chord,
    truth_from_json,
    truth_to_json,
)
from chordp.synth.karplus_strong import (
    allpass_for_delay,
    allpass_phase_delay,
    karplus_strong,
)
from chordp.synth.strings import midi_note, midi_to_hz, partial_frequencies

SR = 44100
EXAMPLES = Path(__file__).parent.parent / "docs/learn/07-string-physics-and-karplus-strong/examples"

# Documented tolerances, in cents.
ADDITIVE_TOLERANCE_CENTS = 0.1  # measured error is below 0.01; the margin covers other seeds
KS_FRACTIONAL_TOLERANCE_CENTS = 0.01
KS_INTEGER_MIN_ERROR_CENTS = 3.0  # at the test frequencies below, plain KS is off by 4 to 16 cents


def _load_measure() -> ModuleType:
    spec = importlib.util.spec_from_file_location("measure_07", EXAMPLES / "measure.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


measure = _load_measure()

CHORD = ((0, 3), (1, 2), (2, 0), (3, 0), (4, 3), (5, 3))  # G major


def test_midi_note_in_standard_tuning() -> None:
    assert midi_note(0, 0) == 40  # E2
    assert midi_note(5, 0) == 64  # E4
    assert midi_to_hz(69) == 440.0
    with pytest.raises(ValueError, match="string must be"):
        midi_note(6, 0)
    with pytest.raises(ValueError, match="fret must be"):
        midi_note(0, 25)


@given(
    f0=st.floats(min_value=50.0, max_value=1500.0),
    b=st.floats(min_value=0.0, max_value=0.01),
)
def test_partial_frequencies_follow_the_formula_below_nyquist(f0: float, b: float) -> None:
    f = partial_frequencies(f0, b, sr=SR)
    n = np.arange(1, len(f) + 1)
    np.testing.assert_allclose(f, n * f0 * np.sqrt(1.0 + b * n * n), rtol=1e-12)
    assert np.all(f < SR / 2)
    nxt = (len(f) + 1) * f0 * np.sqrt(1.0 + b * (len(f) + 1) ** 2)
    assert nxt >= SR / 2  # no partial below Nyquist was dropped


@pytest.mark.parametrize(("f0", "b"), [(82.41, 2e-5), (196.0, 1e-3), (329.63, 1e-2), (110.0, 0.0)])
def test_additive_partials_match_the_formula(f0: float, b: float) -> None:
    y = additive_string(f0, b, sr=SR, duration=2.0, rng=np.random.default_rng(0))
    for f in partial_frequencies(f0, b, sr=SR)[:15]:
        got = measure.measure_peak(y, sr=SR, near=float(f), search_cents=20.0)
        assert abs(measure.cents(got, float(f))) < ADDITIVE_TOLERANCE_CENTS


def test_stiffness_makes_partials_sharp() -> None:
    f = partial_frequencies(100.0, 1e-3, sr=SR)
    assert f[9] > 1000.0  # the 10th partial is 1000 * sqrt(1.1), about 83 cents sharp
    assert 1200 * np.log2(f[9] / 1000.0) == pytest.approx(0.5 * 1200 * np.log2(1.1))


@pytest.mark.parametrize("synth", ["additive", "karplus-strong"])
def test_same_config_and_seed_is_bit_identical(synth: str) -> None:
    config = ChordConfig(CHORD, synth=synth, duration=0.5)  # type: ignore[arg-type]
    y1, t1 = render_chord(config, sr=SR, seed=7)
    y2, t2 = render_chord(config, sr=SR, seed=7)
    assert y1.tobytes() == y2.tobytes()
    assert t1 == t2
    y3, _ = render_chord(config, sr=SR, seed=8)
    assert y3.tobytes() != y1.tobytes()


def test_position_order_does_not_change_the_clip() -> None:
    a, _ = render_chord(ChordConfig(CHORD, duration=0.3), sr=SR, seed=1)
    b, _ = render_chord(ChordConfig(CHORD[::-1], duration=0.3), sr=SR, seed=1)
    assert a.tobytes() == b.tobytes()


def test_clip_has_the_configured_length_and_stays_in_range() -> None:
    y, _ = render_chord(ChordConfig(CHORD, duration=0.5), sr=SR, seed=0)
    assert y.shape == (SR // 2,)
    assert y.dtype == np.float64
    assert np.max(np.abs(y)) == pytest.approx(0.9)


def test_ground_truth_round_trips_through_json() -> None:
    _, notes = render_chord(ChordConfig(CHORD, duration=0.2), sr=SR, seed=0)
    text = truth_to_json(notes)
    assert truth_from_json(text) == notes
    data = json.loads(text)
    assert data["schema_version"] == 1
    assert list(data["notes"][0]) == [
        "string",
        "fret",
        "midi",
        "onset_s",
        "f0_hz",
        "inharmonicity",
        "cents_offset",
    ]
    with pytest.raises(ValueError, match="schema_version"):
        truth_from_json(json.dumps({"schema_version": 2, "notes": []}))


def test_ground_truth_records_are_frozen() -> None:
    note = plan_notes(ChordConfig(((0, 0),)))[0]
    with pytest.raises(AttributeError):
        note.f0_hz = 1.0  # type: ignore[misc]


def test_ground_truth_describes_each_position() -> None:
    notes = plan_notes(ChordConfig(((1, 2), (4, 0))))
    assert [(n.string, n.fret, n.midi) for n in notes] == [(1, 2, 47), (4, 0, 59)]
    assert notes[0].f0_hz == pytest.approx(midi_to_hz(47))
    assert notes[0].cents_offset == 0.0
    assert notes[1].inharmonicity > 0.0


@pytest.mark.parametrize(
    ("direction", "order"), [("down", [0, 1, 2, 3, 4, 5]), ("up", [5, 4, 3, 2, 1, 0])]
)
def test_onsets_follow_the_strum_delay_and_direction(direction: str, order: list[int]) -> None:
    config = ChordConfig(
        tuple((s, 0) for s in range(6)),
        strum_ms=25.0,
        direction=direction,  # type: ignore[arg-type]
    )
    notes = plan_notes(config)
    assert [n.string for n in notes] == order
    np.testing.assert_allclose([n.onset_s for n in notes], np.arange(6) * 0.025)


def test_a_note_is_silent_before_its_onset() -> None:
    # The first note of the strum is rendered first, so with one seed its samples are the same
    # with or without the second note, up to the final scaling.
    both, _ = render_chord(
        ChordConfig(((0, 0), (5, 0)), strum_ms=100.0, duration=0.5), sr=SR, seed=3
    )
    alone, _ = render_chord(ChordConfig(((0, 0),), duration=0.5), sr=SR, seed=3)
    onset = round(0.1 * SR)
    ratio = both[:onset] @ alone[:onset] / (alone[:onset] @ alone[:onset])
    np.testing.assert_allclose(both[:onset], ratio * alone[:onset], atol=1e-12)
    assert np.max(np.abs(both[onset : onset + 200] - ratio * alone[onset : onset + 200])) > 1e-3


def test_notes_after_the_clip_ends_are_still_in_the_ground_truth() -> None:
    y, notes = render_chord(ChordConfig(CHORD, strum_ms=500.0, duration=1.0), sr=SR, seed=0)
    assert len(notes) == 6
    assert notes[-1].onset_s == 2.5
    assert y.shape == (SR,)


def test_detune_shows_in_f0_cents_and_the_signal() -> None:
    detune = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    plain = plan_notes(ChordConfig(((2, 2),), detune_cents=detune))[0]
    for cents in (-30.0, 12.5):
        detuned_cfg = ChordConfig(
            ((2, 2),), detune_cents=(0.0, 0.0, cents, 0.0, 0.0, 0.0), duration=1.5
        )
        note = plan_notes(detuned_cfg)[0]
        assert note.cents_offset == cents
        assert 1200 * np.log2(note.f0_hz / plain.f0_hz) == pytest.approx(cents)
        y, _ = render_chord(detuned_cfg, sr=SR, seed=0)
        first_partial = note.f0_hz * np.sqrt(1.0 + note.inharmonicity)
        got = measure.measure_peak(y, sr=SR, near=first_partial, search_cents=60.0)
        assert abs(measure.cents(got, first_partial)) < ADDITIVE_TOLERANCE_CENTS


def test_detune_applies_to_the_string_not_the_chord_order() -> None:
    config = ChordConfig(((0, 0), (3, 0)), detune_cents=(5.0, 0.0, 0.0, -7.0, 0.0, 0.0))
    by_string = {n.string: n.cents_offset for n in plan_notes(config)}
    assert by_string == {0: 5.0, 3: -7.0}


@pytest.mark.parametrize(
    "config",
    [
        ChordConfig(()),
        ChordConfig(((0, 0), (0, 2))),
        ChordConfig(((6, 0),)),
        ChordConfig(((0, 0),), detune_cents=(0.0,)),
        ChordConfig(((0, 0),), strum_ms=-1.0),
        ChordConfig(((0, 0),), direction="sideways"),  # type: ignore[arg-type]
    ],
)
def test_invalid_configs_are_rejected(config: ChordConfig) -> None:
    with pytest.raises(ValueError, match=r"positions|detune_cents|strum_ms|direction|string"):
        plan_notes(config)


@given(
    freq=st.floats(min_value=50.0, max_value=2000.0),
    delay=st.floats(min_value=0.5, max_value=1.5),
)
def test_allpass_coefficient_inverts_the_phase_delay(freq: float, delay: float) -> None:
    a = allpass_for_delay(delay, freq, sr=SR)
    assert -1.0 < a < 1.0
    assert allpass_phase_delay(a, freq, sr=SR) == pytest.approx(delay, abs=1e-9)


FREQS = [82.41, 196.0, 440.0, 659.26, 1000.0]


@pytest.mark.parametrize("f0", FREQS)
def test_fractional_delay_tunes_within_tolerance(f0: float) -> None:
    err = measure.pitch_error_cents(f0, sr=SR, fractional=True)
    assert abs(err) < KS_FRACTIONAL_TOLERANCE_CENTS


@pytest.mark.parametrize("f0", FREQS)
def test_integer_delay_is_measurably_worse(f0: float) -> None:
    frac = abs(measure.pitch_error_cents(f0, sr=SR, fractional=True))
    integer = abs(measure.pitch_error_cents(f0, sr=SR, fractional=False))
    if f0 > 100.0:
        assert integer > KS_INTEGER_MIN_ERROR_CENTS
    assert integer > 10 * frac


def test_karplus_strong_decays_and_stays_finite() -> None:
    y = karplus_strong(196.0, 1e-4, sr=SR, duration=3.0, rng=np.random.default_rng(0))
    assert np.all(np.isfinite(y))
    assert np.max(np.abs(y[-SR // 10 :])) < 0.1 * np.max(np.abs(y[: SR // 10]))


def test_dispersion_allpass_moves_partials_towards_the_formula() -> None:
    f0, b = 329.63, 3e-4
    target = partial_frequencies(f0, b, sr=SR)[:6]

    def worst_error(dispersion: bool) -> float:
        y = karplus_strong(
            f0, b, sr=SR, duration=1.5, rng=np.random.default_rng(0), dispersion=dispersion
        )
        got = [
            measure.measure_peak(y[2000:], sr=SR, near=float(f), search_cents=40.0) for f in target
        ]
        return max(abs(measure.cents(g, float(f))) for g, f in zip(got, target, strict=True))

    assert worst_error(True) < 0.25 * worst_error(False)


def test_too_high_f0_is_rejected() -> None:
    with pytest.raises(ValueError, match="too high"):
        karplus_strong(30000.0, 0.0, sr=SR, duration=0.1, rng=np.random.default_rng(0))


def test_note_truth_is_hashable_and_comparable() -> None:
    a = NoteTruth(0, 0, 40, 0.0, 82.4, 2e-5, 0.0)
    assert a == NoteTruth(0, 0, 40, 0.0, 82.4, 2e-5, 0.0)
    assert len({a, a}) == 1
