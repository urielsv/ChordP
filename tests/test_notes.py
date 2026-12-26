"""Note stage: the Protocol contract on two bin spacings, the iterations and their stop rule."""

import dataclasses
import itertools

import numpy as np
import pytest

from bench.clips import bench_clips
from bench.estimators import harmonic_summation_log, harmonic_summation_stft
from bench.run import Estimator, evaluate
from bench.score import Score, score_strum
from chordp.dsp.stft import RealArray
from chordp.pitch.notes import NoteConfig, NoteEstimator, frame_rms, harmonic_summation
from chordp.synth.chord import ChordConfig, render_chord
from chordp.synth.strings import cents_between, midi_to_hz

SR = 22_050

# Every implementation of the NoteEstimator Protocol. librosa has no equivalent of this stage.
IMPLEMENTATIONS: dict[str, NoteEstimator] = {"harmonic-summation": harmonic_summation}
SPACINGS = ("linear", "logarithmic")


def _bins(spacing: str) -> RealArray:
    if spacing == "linear":
        return np.arange(1, 4097) * SR / 8192
    return 65.0 * 2.0 ** (np.arange(36 * 7) / 36)


def _lines(freqs: RealArray, partials: dict[float, float]) -> RealArray:
    """A drawn spectrum: one narrow bump per partial (Hz to magnitude), no audio involved."""
    width = np.gradient(freqs)
    out = np.zeros(len(freqs))
    for f, a in partials.items():
        out = np.maximum(out, a * np.exp(-(((freqs - f) / width) ** 2)))
    return out


def _string(f0: float, count: int = 10, b: float = 0.0) -> dict[float, float]:
    return {n * f0 * float(np.sqrt(1 + b * n * n)): 1.0 / n for n in range(1, count + 1)}


@pytest.mark.parametrize("name", IMPLEMENTATIONS)
@pytest.mark.parametrize("spacing", SPACINGS)
def test_a_single_string_is_one_note(name: str, spacing: str) -> None:
    freqs = _bins(spacing)
    for f0 in (110.0, 196.0 * 2 ** (30 / 1200), 440.0):
        out = IMPLEMENTATIONS[name](_lines(freqs, _string(f0)), freqs, NoteConfig())
        assert len(out.frequencies) == 1
        assert abs(cents_between(out.frequencies[0], f0)) < 10.0


@pytest.mark.parametrize("name", IMPLEMENTATIONS)
@pytest.mark.parametrize("spacing", SPACINGS)
def test_three_strings_are_three_notes(name: str, spacing: str) -> None:
    freqs = _bins(spacing)
    truth = [midi_to_hz(m) for m in (45, 52, 61)]  # A2 E3 C#4
    spectrum = np.maximum.reduce([_lines(freqs, _string(f)) for f in truth])
    out = IMPLEMENTATIONS[name](spectrum, freqs, NoteConfig())
    assert len(out.frequencies) == 3
    for found, f in zip(sorted(out.frequencies), truth, strict=True):
        assert abs(cents_between(found, f)) < 20.0


@pytest.mark.parametrize("name", IMPLEMENTATIONS)
def test_the_level_of_the_clip_does_not_matter(name: str) -> None:
    freqs = _bins("linear")
    spectrum = _lines(freqs, _string(110.0) | _string(164.8))
    quiet = IMPLEMENTATIONS[name](1e-4 * spectrum, freqs, NoteConfig())
    loud = IMPLEMENTATIONS[name](spectrum, freqs, NoteConfig())
    np.testing.assert_allclose(quiet.frequencies, loud.frequencies)


@pytest.mark.parametrize("name", IMPLEMENTATIONS)
def test_silence_has_no_notes(name: str) -> None:
    freqs = _bins("linear")
    out = IMPLEMENTATIONS[name](np.zeros(len(freqs)), freqs, NoteConfig())
    assert out.frequencies == ()
    assert out.iterations == ()


def test_the_partials_of_a_note_span_at_most_twice_the_tolerance() -> None:
    """A candidate between two partials reaches both while they are within 35 cents of it."""
    freqs = (
        np.arange(1, 40_000, dtype=np.float64) * 0.05
    )  # fine bins: the peaks land where we put them
    config = NoteConfig(tolerance_cents=35.0)
    for cents, matched in ((60.0, True), (80.0, False)):
        partials = {200.0: 1.0, 400.0 * 2 ** (cents / 1200): 0.01}
        first = harmonic_summation(_lines(freqs, partials), freqs, config).iterations[0]
        # The quiet partial moves f0 by a fraction of its own offset, so f0 stays near 200 Hz.
        assert abs(cents_between(first.f0_hz, 200.0)) < 10.0
        assert (2 in {p.number for p in first.partials}) == matched


def test_an_iteration_says_what_was_scored_chosen_and_cancelled() -> None:
    freqs = _bins("linear")
    out = harmonic_summation(_lines(freqs, _string(110.0) | _string(164.8)), freqs, NoteConfig())
    first, second = out.iterations[:2]
    assert first.salience.shape == out.candidates_hz.shape
    best = out.candidates_hz[np.argmax(first.salience)]
    assert abs(cents_between(first.f0_hz, best)) < 40.0
    assert first.peak_salience == first.salience.max()
    assert first.partials[0].number == 1
    # What one iteration cancels is exactly what the next one no longer sees.
    removed = np.zeros(len(first.residual))
    for p in first.partials:
        assert 0.0 < p.cancelled <= first.residual[p.peak]
        removed[p.peak] += p.cancelled
    np.testing.assert_allclose(second.residual, first.residual - removed)
    # The input is not touched by the iterations: the first residual is the compressed spectrum.
    np.testing.assert_allclose(
        first.residual, (out.peaks.magnitudes / out.peaks.magnitudes.max()) ** 0.5
    )


def test_it_stops_at_the_first_note_that_does_not_raise_the_score() -> None:
    freqs = _bins("linear")
    out = harmonic_summation(_lines(freqs, _string(110.0) | _string(164.8)), freqs, NoteConfig())
    *kept, last = out.iterations
    assert all(i.accepted for i in kept)
    assert not last.accepted
    assert out.frequencies == tuple(i.f0_hz for i in kept)
    totals = np.cumsum([i.peak_salience for i in out.iterations])
    expected = totals / np.arange(1, len(totals) + 1) ** 0.70
    np.testing.assert_allclose([i.score for i in out.iterations], expected)
    assert last.score <= kept[-1].score


def test_it_never_reports_more_notes_than_strings() -> None:
    freqs = _bins("linear")
    spectrum = np.random.default_rng(0).random(len(freqs))
    out = harmonic_summation(spectrum, freqs, NoteConfig(polyphony_exponent=0.0))
    assert len(out.frequencies) == 6


def test_no_pitch_is_reported_twice() -> None:
    freqs = _bins("linear")
    config = NoteConfig(polyphony_exponent=0.0, cancellation=0.1)
    out = harmonic_summation(_lines(freqs, _string(110.0)), freqs, config)
    found = sorted(out.frequencies)
    assert all(cents_between(b, a) > 50.0 for a, b in itertools.pairwise(found))


def test_frames_are_joined_by_their_mean_power() -> None:
    np.testing.assert_allclose(frame_rms(np.array([[3.0, 4.0], [0.0, 0.0]])), [12.5**0.5, 0.0])
    with pytest.raises(ValueError, match="frames"):
        frame_rms(np.zeros((4, 0)))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("f_min", 0.0),
        ("f_max", 50.0),
        ("candidate_step_cents", 0.0),
        ("harmonics", 0),
        ("tolerance_cents", 0.0),
        ("tolerance_cents", 60.0),
        ("compression", 0.0),
        ("compression", 1.5),
        ("cancellation", -0.1),
        ("polyphony_exponent", 1.5),
        ("max_notes", 0),
    ],
)
def test_bad_settings_are_rejected(field: str, value: float) -> None:
    with pytest.raises(ValueError, match=field):
        dataclasses.replace(NoteConfig(), **{field: value})


@pytest.mark.parametrize("estimator", [harmonic_summation_stft, harmonic_summation_log])
def test_an_open_fifth_from_audio_through_both_transforms(estimator: Estimator) -> None:
    config = ChordConfig(((0, 0), (1, 2)), duration=1.0, detune_cents=(20.0,) * 6)
    y, truth = render_chord(config, sr=SR, seed=3)
    score = score_strum(truth, estimator(y, sr=SR))
    assert (score.matched, score.octave, score.extra) == (2, 0, 0)


def test_a_floor_for_the_bench_on_the_additive_synth() -> None:
    """Measured on seed 0: recall 92.6 %, precision 100 %. A floor, not a target."""
    clips = [c for c in bench_clips(0) if c.synth == "additive"]
    total = sum((r.score for r in evaluate(harmonic_summation_stft, clips)), Score())
    assert total.recall > 0.88
    assert total.precision > 0.97
