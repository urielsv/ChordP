"""The numbers of chapter 11: the example by hand, the math, the side trips and the exercises."""

import math
import wave
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from make_sounds import SR, main, sounds
from scores import implied_note, largest_partial, product_score, repeat_score, shared_partials
from two_notes import Peaks, cancel, find_notes, salience, string, together

from chordp.dsp.stft import StftConfig, stft
from chordp.pitch.notes import (
    NoteConfig,
    NoteEstimate,
    frame_rms,
    harmonic_summation,
    partial_weights,
)
from chordp.pitch.peaks import nearest_note
from chordp.synth.chord import ChordConfig, render_chord
from chordp.synth.strings import midi_to_hz

CANDIDATES = [55, 110, 165, 220, 330, 440]
A2_E3 = together(string(110, 24), string(165, 18))


def saliences(peaks: Peaks, candidates: list[int] = CANDIDATES) -> list[float]:
    return [round(salience(peaks, f), 2) for f in candidates]


def test_two_notes_by_hand() -> None:
    assert A2_E3 == {110: 24, 165: 18, 220: 12, 330: 17, 440: 6, 495: 6, 660: 4.5}
    assert saliences(A2_E3) == [21.0, 37.17, 29.62, 16.5, 19.25, 6.0]
    left = cancel(A2_E3, 110)
    assert list(left.values()) == pytest.approx([0, 18, 6, 11.33, 4.5, 6, 4.5], abs=0.01)
    assert saliences(left) == [7.5, 7.9, 26.79, 9.75, 13.58, 4.5]
    last = cancel(left, 165)
    assert saliences(last) == [1.5, 6.01, 5.01, 9.38, 7.35, 4.5]
    s1, s2, s3 = 37.17, 26.79, 9.38
    assert (s1 + s2) / 2**0.67 == pytest.approx(40.2, abs=0.01)
    assert (s1 + s2 + s3) / 3**0.67 == pytest.approx(35.1, abs=0.05)
    assert find_notes(A2_E3, CANDIDATES) == [110, 165]


def test_one_string_and_its_octave() -> None:
    a2 = string(110, 24)
    assert salience(a2, 110) == pytest.approx(34.17, abs=0.01)
    left = cancel(a2, 110)
    assert [round(v, 2) for v in left.values()] == [0, 6, 5.33, 4.5]
    assert salience(left, 220) == max(salience(left, f) for f in CANDIDATES) == 8.25
    assert pytest.approx(0.24, abs=0.005) == 8.25 / 34.17
    assert find_notes(a2, CANDIDATES) == [110]


def test_a_played_octave_is_missed_by_a_hair() -> None:
    both = together(string(110, 24), string(220, 24))
    assert both == {110: 24, 220: 36, 330: 8, 440: 18, 660: 8, 880: 6}
    assert salience(both, 110) == pytest.approx(salience(both, 220)) == pytest.approx(49.17, 1e-3)
    second = salience(cancel(both, 110), 220)
    assert second == pytest.approx(28.92, abs=0.01)
    assert second / salience(both, 110) == pytest.approx(0.588, abs=0.001)
    assert pytest.approx(0.591, abs=0.001) == 2**0.67 - 1
    assert find_notes(both, CANDIDATES) == [110]


@pytest.mark.parametrize(("p", "q"), [(2, 1), (1, 2), (3, 1), (3, 2), (4, 3), (5, 4)])
def test_an_ideal_string_scores_one_over_pq_at_the_ratio_p_to_q(p: int, q: int) -> None:
    n = np.arange(1, 100_001)
    own = np.sum(1.0 / n**2)
    other = np.sum(1.0 / (q * n) / (p * n))  # partial qk is harmonic pk...
    assert own == pytest.approx(math.pi**2 / 6, abs=1e-4)
    assert other / own == pytest.approx(1 / (p * q))
    assert shared_partials(Fraction(p, q)) == Fraction(1, q)


def test_equal_weights_cannot_tell_the_octave_below() -> None:
    a = 24 / np.arange(1, 1001)
    assert a[:500].sum() / a.sum() == pytest.approx(0.907, abs=0.001)  # f0/2 reaches only half


def test_after_cancelling_the_octave_of_an_ideal_string_keeps_a_third() -> None:
    k = np.arange(1, 100_001)
    assert np.sum(1.0 / k**3.0) == pytest.approx(1.202, abs=0.0005)
    assert 1 / 2 - 1.202 / (4 * math.pi**2 / 6) == pytest.approx(0.317, abs=0.001)
    left = np.sum((1 / k) * (1 / (2 * k)) * (1 - 1 / (2 * k)))
    assert left / (math.pi**2 / 6) == pytest.approx(0.317, abs=0.001)


def test_the_parabola() -> None:
    a, b, c = 2.0, 3.0, 2.5
    delta = (a - c) / (2 * (a - 2 * b + c))
    assert delta == pytest.approx(1 / 6)
    x = np.linspace(-1, 1, 200_001)
    y = b + (c - a) / 2 * x + (a - 2 * b + c) / 2 * x**2
    assert x[np.argmax(y)] == pytest.approx(delta, abs=1e-4)
    bin_hz = 22050 / 8192
    assert bin_hz == pytest.approx(2.69, abs=0.005)
    assert 1200 * math.log2(1 + bin_hz / 82.41) == pytest.approx(55.6, abs=0.1)


def test_three_scores() -> None:
    a2 = string(110, 24)
    f0s = (55, 110, 220)
    assert [product_score(a2, f) for f in f0s] == [0, 24 * 12 * 8 * 6, 0]
    assert [round(repeat_score(a2, f)) for f in f0s] == [410, 410, -230]
    middle: Peaks = {110: 24, 330: 8}  # plucked in the middle: no even partials
    assert product_score(middle, 110) == 0
    assert salience(middle, 110) == pytest.approx(26.67, abs=0.01)


def test_common_divisors() -> None:
    lists = [{Fraction(f, n) for n in range(1, 5)} for f in (220, 330, 440)]
    assert set.intersection(*lists) == {110}


@pytest.mark.parametrize(
    ("chord", "root"),
    [
        ((4, 5, 6), 4),
        ((5, 6, 8), 4),
        ((3, 4, 5), 4),
        ((10, 12, 15), 10),
        ((12, 15, 20), 10),
        ((15, 20, 24), 10),
        ((2, 3), 2),
    ],
)
def test_the_implied_note_is_the_root_some_octaves_down(chord: tuple[int, ...], root: int) -> None:
    octaves = math.log2(root / implied_note(chord))
    assert octaves == int(octaves) >= 1


def test_exercise_1() -> None:
    peaks = together(string(330, 24), string(440, 18))
    candidates = [110, 220, 330, 440, 660]
    assert peaks == {330: 24, 440: 18, 660: 12, 880: 9, 990: 8, 1320: 12, 1760: 4.5}
    assert saliences(peaks, candidates) == [12.5, 15.25, 35.67, 27.62, 18.0]
    left = cancel(peaks, 330)
    assert left[1320] == 9
    assert saliences(left, candidates) == [4.5, 13.25, 7.03, 26.62, 10.5]
    last = cancel(left, 440)
    assert max(saliences(last, candidates)) == saliences(last, candidates)[4] == 9.0
    assert find_notes(peaks, candidates) == [330, 440]
    assert pytest.approx(39.15, abs=0.01) == (35.67 + 26.62) / 2**0.67
    assert pytest.approx(34.15, abs=0.01) == (35.67 + 26.62 + 9) / 3**0.67


def test_exercise_2() -> None:
    strings = [Fraction(3, 2), Fraction(2), Fraction(5, 2), Fraction(3), Fraction(4)]
    assert [shared_partials(r) for r in strings] == [Fraction(1, 2), 1, Fraction(1, 2), 1, 1]


def test_exercise_3() -> None:
    needed = [((j + 1) / j) ** 0.67 - 1 for j in range(1, 6)]
    assert needed == pytest.approx([0.591, 0.312, 0.213, 0.161, 0.130], abs=0.0006)
    assert [(j + 1) / j - 1 for j in range(1, 6)] == pytest.approx([1 / j for j in range(1, 6)])


def test_exercise_4() -> None:
    assert largest_partial(1e-4) == 20
    assert 600 * math.log2(1 + 1e-4 * 20**2) == pytest.approx(33.9, abs=0.1)
    assert 600 * math.log2(1 + 1e-4 * 21**2) == pytest.approx(37.4, abs=0.1)
    assert largest_partial(3e-4) == 11
    assert 1200 * math.log2(20 / 19) == pytest.approx(88.8, abs=0.1)


def test_exercise_5() -> None:
    found = {
        h: find_notes(together(string(110, 24), string(220, h)), CANDIDATES) for h in range(61)
    }
    assert all(found[h] == [110] for h in range(25))
    assert all(found[h] == [220] for h in range(25, 61))
    peaks = together(string(110, 24), string(220, 25))
    assert salience(peaks, 220) == pytest.approx(50.6, abs=0.05)
    assert salience(cancel(peaks, 220), 110) == pytest.approx(29.0, abs=0.05)


def by_prediction(peaks: Peaks, f0: int) -> Peaks:
    left = dict(peaks)
    for n in range(1, 5):
        if n * f0 in left:
            left[n * f0] -= min(left[n * f0], peaks[f0] / n)
    return left


def test_exercise_6() -> None:
    def ratio(h: int) -> float:
        peaks = together(string(110, 24), string(220, h))
        return salience(by_prediction(peaks, 110), 220) / salience(peaks, 110)

    assert by_prediction(string(110, 24), 110) == {110: 0, 220: 0, 330: 0, 440: 0}
    accepted = [h for h in range(25) if ratio(h) > 2**0.67 - 1]
    assert accepted == [20, 21, 22, 23, 24]


def test_exercise_7() -> None:
    from_the_middle = {110 * n: 24 / n for n in (1, 3, 5, 7)}  # A2 without its even partials
    assert together(from_the_middle, string(220, 12)) == string(110, 24, partials=8)


def test_the_real_stage() -> None:
    """The predictions of "Try it": which notes, and the salience of the second over the first."""

    def stage(positions: tuple[tuple[int, int], ...], **settings: float) -> NoteEstimate:
        y, _ = render_chord(ChordConfig(positions, duration=2.0), sr=22050, seed=0)
        spectrum = frame_rms(np.abs(stft(y, 22050, StftConfig(n_fft=8192, center=False))))
        frequencies = np.arange(len(spectrum)) * 22050 / 8192
        return harmonic_summation(spectrum, frequencies, replace(NoteConfig(), **settings))

    def run(positions: tuple[tuple[int, int], ...], **settings: float) -> tuple[list[int], float]:
        found = stage(positions, **settings)
        first, second = found.iterations[:2]
        notes = [nearest_note(f)[0] for f in found.frequencies]
        return notes, second.peak_salience / first.peak_salience

    a2, a3 = (1, 0), (3, 2)
    assert run((a2,)) == ([45], pytest.approx(0.51, abs=0.02))
    assert run((a2, a3)) == ([45, 57], pytest.approx(0.74, abs=0.02))
    assert run((a2,), polyphony_exponent=0.5)[0] == [45, 57, 64]
    e_major = ((0, 0), (1, 2), (2, 2), (3, 1), (4, 0), (5, 0))
    assert run(e_major)[0] == [40, 47, 52, 56]  # E2 B2 E3 G#3: neither B3 nor E4
    rounds = stage(e_major).iterations
    assert rounds[2].peak_salience == pytest.approx(0.97, abs=0.01)
    for midi, left in ((59, 0.69), (64, 0.67)):
        near = np.abs(1200 * np.log2(stage(e_major).candidates_hz / midi_to_hz(midi))) < 40
        assert rounds[4].salience[near].max() == pytest.approx(left, abs=0.01)
    needed = rounds[3].score * 5**0.67 - rounds[3].score * 4**0.67
    assert needed == pytest.approx(0.71, abs=0.01)
    assert pytest.approx(223.8, abs=0.06) == 220 * 2 ** (30 / 1200)  # octave-sharp


def test_the_weights_of_the_paper() -> None:
    g = partial_weights(np.full(1, 110.0), NoteConfig())[0]
    assert g[[0, 1, 9, 19]] == pytest.approx([0.377, 0.300, 0.114, 0.064], abs=0.0005)


def test_the_script_writes_every_sound(tmp_path: Path) -> None:
    main(str(tmp_path))
    assert sorted(p.stem for p in tmp_path.glob("*.wav")) == sorted(sounds())
    assert all(np.max(np.abs(y)) < 1 for y in sounds().values())
    with wave.open(str(tmp_path / "octave-late.wav")) as f:
        assert (f.getframerate(), f.getnframes()) == (SR, round(1.5 * SR))
