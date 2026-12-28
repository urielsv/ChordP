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


def _string(f0: float, count: int = 10, b: float = 0.0, slope: float = 1.0) -> dict[float, float]:
    """Partial n has 1 / n**slope of the height of the first."""
    return {n * f0 * float(np.sqrt(1 + b * n * n)): n**-slope for n in range(1, count + 1)}


@pytest.mark.parametrize("name", IMPLEMENTATIONS)
@pytest.mark.parametrize("spacing", SPACINGS)
def test_a_single_string_is_one_note(name: str, spacing: str) -> None:
    freqs = _bins(spacing)
    for f0 in (110.0, 196.0 * 2 ** (30 / 1200), 440.0):
        out = IMPLEMENTATIONS[name](_lines(freqs, _string(f0)), freqs, NoteConfig())
        assert len(out.frequencies) == 1
        assert abs(cents_between(out.frequencies[0], f0)) < 10.0


@pytest.mark.parametrize("name", IMPLEMENTATIONS)
@pytest.mark.parametrize("b", [0.0, 2e-5, 1e-4])
@pytest.mark.parametrize("f0", [82.4, 110.0, 146.8])
def test_partials_above_the_last_scored_one_are_not_a_second_note(
    name: str, f0: float, b: float
) -> None:
    """A low string has some 70 partials under 6 kHz, and a note is scored on its first 20.

    The octave would reach partials 22 to 40 with its own harmonics 11 to 20.
    """
    freqs = _bins("linear")
    spectrum = _lines(freqs, _string(f0, count=int(6000 / f0), b=b))
    out = IMPLEMENTATIONS[name](spectrum, freqs, NoteConfig())
    assert len(out.frequencies) == 1
    assert abs(cents_between(out.frequencies[0], f0)) < 15.0


DRAWN_PITCHES = (40, 42, 45, 47, 50, 52, 55, 57, 59, 62, 64, 69)


def _drawn_strings(kind: str) -> list[dict[float, float]]:
    """Single strings, at 12 pitches and several stiffnesses, up to 6 kHz unless said."""
    rng = np.random.default_rng(300)
    strings: list[dict[float, float]] = []
    for midi in DRAWN_PITCHES:
        f0 = midi_to_hz(midi)
        top = int(6000 / f0)
        if kind == "1/n":
            for b in (0.0, 2e-5, 1e-4, 3e-4):
                strings += [_string(f0, min(count, top), b) for count in (20, 30, top)]
        elif kind == "slopes":
            for b in (0.0, 2e-5):
                strings += [_string(f0, top, b, slope) for slope in (0.7, 0.85, 1.15, 1.3)]
        else:
            for b in (0.0, 2e-5, 1e-4, 4e-4):
                for _ in range(3):
                    kept = {f: a for f, a in _string(f0, top, b).items() if f <= 6000}
                    strings.append({f: a * np.exp(rng.normal(0, 0.3)) for f, a in kept.items()})
    return strings


@pytest.mark.parametrize(
    ("kind", "total", "wrong"),
    [
        ("1/n", 144, {0.66: 10, 0.67: 0, 0.70: 0}),
        ("slopes", 96, {0.67: 18, 0.70: 0}),
        ("random amplitudes", 144, {0.67: 45, 0.70: 14}),
    ],
)
def test_how_many_drawn_strings_are_more_than_one_note(
    kind: str, total: int, wrong: dict[float, int]
) -> None:
    """The robustness that gamma buys. NoteConfig and chapter 11 quote these counts."""
    freqs = _bins("linear")
    spectra = [_lines(freqs, partials) for partials in _drawn_strings(kind)]
    assert len(spectra) == total
    for gamma, expected in wrong.items():
        config = NoteConfig(polyphony_exponent=gamma)
        notes = [len(harmonic_summation(s, freqs, config).frequencies) for s in spectra]
        assert sum(n != 1 for n in notes) == expected


@pytest.mark.parametrize("name", IMPLEMENTATIONS)
def test_the_octave_of_a_note_is_still_found_when_it_was_played(name: str) -> None:
    freqs = _bins("linear")
    low, high = _string(110.0, count=54), _string(220.0, count=27)
    spectrum = _lines(freqs, {f: a + high.get(f, 0.0) for f, a in low.items()})
    out = IMPLEMENTATIONS[name](spectrum, freqs, NoteConfig())
    assert sorted(round(f / 110.0) for f in out.frequencies) == [1, 2]


def test_a_string_with_the_randomness_of_a_noise_pluck_often_splits() -> None:
    """The partials of white noise have Rayleigh magnitudes: they vary by 52 % of their mean."""
    rng = np.random.default_rng(300)
    freqs = _bins("linear")
    split = 0
    for _ in range(200):
        partials = {f: a * rng.rayleigh() for f, a in _string(110.0, 20).items()}
        notes = harmonic_summation(_lines(freqs, partials), freqs, NoteConfig()).frequencies
        split += len(notes) != 1
    assert split == 74  # chapter 11 quotes this count


def test_the_margin_of_gamma_on_ideal_strings_is_small() -> None:
    """A string stays one note while 2**gamma - 1 is over the ratio of its first two saliences."""
    freqs = _bins("linear")
    config = NoteConfig(polyphony_exponent=1.0)
    needed = 0.0
    for partials in _drawn_strings("1/n"):
        first, second = harmonic_summation(_lines(freqs, partials), freqs, config).iterations[:2]
        needed = max(needed, float(np.log2(1 + second.peak_salience / first.peak_salience)))
    assert NoteConfig().polyphony_exponent - needed == pytest.approx(0.007, abs=0.001)


def test_the_limits_of_the_noise_gate() -> None:
    """Known: noise much shorter than the frame can pass, and so does a sparse spectrum."""
    rng = np.random.default_rng(301)
    short = [harmonic_summation_stft(rng.standard_normal(SR // 20), sr=SR) for _ in range(60)]
    assert sum(len(notes) > 0 for notes in short) > 20
    freqs = _bins("linear")
    sine = harmonic_summation(_lines(freqs, {440.0: 1.0}), freqs, NoteConfig())
    assert np.median(sine.iterations[0].salience) == 0.0
    assert len(sine.frequencies) == 1


@pytest.mark.parametrize("estimator", [harmonic_summation_stft])
@pytest.mark.parametrize("kind", ["white", "pink", "quiet", "short", "click"])
def test_noise_has_no_notes(estimator: Estimator, kind: str) -> None:
    for seed in range(5):
        noise = np.random.default_rng(seed).standard_normal(SR)
        y = {
            "white": noise,
            "pink": np.fft.irfft(np.fft.rfft(noise) / np.sqrt(np.arange(SR // 2 + 1) + 1)),
            "quiet": 1e-9 * noise,
            "short": noise[: SR // 5],
            "click": np.eye(1, SR, SR // 2 + 100 * seed)[0],
        }[kind]
        assert estimator(y, sr=SR) == ()


def test_a_strum_under_noise_as_strong_as_itself_is_not_taken_for_noise() -> None:
    config = ChordConfig(((0, 0), (1, 2), (2, 2)), duration=1.0)
    y, _ = render_chord(config, sr=SR, seed=0)
    noise = np.random.default_rng(0).standard_normal(len(y)) * np.sqrt(np.mean(y**2))
    assert len(harmonic_summation_stft(y + noise, sr=SR)) > 0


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
    expected = totals / np.arange(1, len(totals) + 1) ** 0.67
    np.testing.assert_allclose([i.score for i in out.iterations], expected)
    assert last.score <= kept[-1].score


def test_it_never_reports_more_notes_than_strings() -> None:
    freqs = _bins("linear")
    spectrum = np.random.default_rng(0).random(len(freqs))
    config = NoteConfig(polyphony_exponent=0.0, min_prominence=0.0)
    out = harmonic_summation(spectrum, freqs, config)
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
        ("min_prominence", -1.0),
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
    """Measured on seed 0: recall 88.9 %, precision 100 %. A floor, not a target."""
    clips = [c for c in bench_clips(0) if c.synth == "additive"]
    total = sum((r.score for r in evaluate(harmonic_summation_stft, clips)), Score())
    assert total.recall > 0.86
    assert total.precision > 0.97
