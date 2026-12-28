"""The numbers printed in chapter 01: the example by hand, the text and the exercises."""

import re
import wave
from itertools import pairwise
from math import log2, log10, pi, sqrt
from pathlib import Path

import numpy as np
import pytest
from make_sounds import LOW_E, main, sounds
from notes_and_levels import SR, add_levels, cents, level_db, note_and_cents, string_note

from chordp.synth.strings import STANDARD_TUNING_MIDI, midi_to_hz

RHO, C = 1.2, 343.0  # air at 20 °C: density in kg/m3, speed of sound in m/s


def test_waves_in_air() -> None:
    assert pytest.approx(4.16, abs=0.005) == C / 82.41
    assert pytest.approx(3.12, abs=0.005) == C / 110
    assert pytest.approx(9.09, abs=0.005) == 1000 / 110
    assert pytest.approx(1e-5, rel=0.02) == 1 / 101_325


def test_note_names_agree_with_the_project() -> None:
    names = [note_and_cents(midi_to_hz(m))[0] for m in STANDARD_TUNING_MIDI]
    assert names == ["E2", "A2", "D3", "G3", "B3", "E4"]
    assert note_and_cents(261.63)[0] == "C4"
    assert note_and_cents(440 * 2 ** (-10 / 12))[0] == "B3"


def test_the_partials_of_the_low_e() -> None:
    found = [note_and_cents(n * LOW_E) for n in range(1, 8)]
    assert [name for name, _ in found] == ["E2", "E3", "B3", "E4", "G#4", "B4", "D5"]
    np.testing.assert_allclose([c for _, c in found], [0, 0, 2, 0, -14, 2, -31], atol=0.5)
    freqs = [82.4, 164.8, 247.2, 329.6, 412.0, 494.4, 576.8]
    np.testing.assert_allclose(LOW_E * np.arange(1, 8), freqs, atol=0.06)
    assert 12 * log2(3) == pytest.approx(19.02, abs=0.005)


def test_steps_of_a_semitone() -> None:
    assert pytest.approx(1.0595, abs=5e-5) == 2 ** (1 / 12)
    e, f = 440 * 2 ** (-29 / 12), 440 * 2 ** (-28 / 12)
    assert f - e == pytest.approx(4.9, abs=0.05)
    e5 = 440 * 2 ** (7 / 12)
    assert e5 * (2 ** (1 / 12) - 1) == pytest.approx(39.2, abs=0.05)
    assert cents(442, 440) == pytest.approx(7.85, abs=0.005)
    assert cents(84.41, 82.41) == pytest.approx(41.5, abs=0.05)
    assert cents(661.26, 659.26) == pytest.approx(5.2, abs=0.05)


def test_decibels() -> None:
    assert level_db(2, 1) == pytest.approx(6.02, abs=0.005)
    assert level_db(1, 10) == pytest.approx(-20)
    assert level_db(0.02, 20e-6) == pytest.approx(60)
    assert level_db(1, 20e-6) == pytest.approx(94, abs=0.05)
    assert add_levels([60, 60]) == pytest.approx(63, abs=0.05)
    assert add_levels([60] * 10) == pytest.approx(70)
    assert add_levels([60, 40]) == pytest.approx(60.04, abs=0.005)
    assert pytest.approx(1e-12, rel=0.03) == (20e-6) ** 2 / (RHO * C)


def test_the_quietest_sound_moves_the_air_less_than_an_atom() -> None:
    peak = sqrt(2) * 20e-6 / (2 * pi * 1000 * RHO * C)
    assert peak == pytest.approx(1.1e-11, rel=0.01)
    loud = sqrt(2) * 20 / (2 * pi * 1000 * RHO * C)  # 120 dB
    assert loud == pytest.approx(1.1e-5, rel=0.01)
    # Twice the distance.
    assert 10 * log10(1 / 4) == pytest.approx(-6.02, abs=0.005)


def test_the_string() -> None:
    assert pytest.approx(106.8, abs=0.05) == 2 * 0.648 * LOW_E
    where = [1 - 2 ** (-fret / 12) for fret in (12, 7, 5, 4)]
    np.testing.assert_allclose(where, [0.5, 0.3326, 0.2508, 0.2063], atol=5e-5)


def test_twelve_fifths_are_not_seven_octaves() -> None:
    assert pytest.approx(129.75, abs=0.005) == 1.5**12
    assert 12 * cents(3, 2) - 7 * 1200 == pytest.approx(23.5, abs=0.05)
    assert cents(3, 2) == pytest.approx(701.96, abs=0.005)
    assert cents(5, 4) == pytest.approx(386.3, abs=0.05)
    assert pytest.approx(0.37, abs=0.005) == 3 * 110 - 4 * LOW_E
    errors = {n: abs(round(n * log2(1.5)) / n - log2(1.5)) * 1200 for n in range(5, 54)}
    assert errors[12] == pytest.approx(1.955, abs=5e-4)
    assert errors[29] == pytest.approx(1.493, abs=5e-4)
    assert min(errors[n] for n in range(5, 41)) == errors[29]
    assert (errors[41], errors[53]) == pytest.approx((0.484, 0.068), abs=5e-4)
    g = LOW_E * (4 / 3) ** 3
    assert cents(g, midi_to_hz(55)) == pytest.approx(-5.9, abs=0.05)


def test_exercises() -> None:
    # 1
    assert note_and_cents(196.9) == ("G3", pytest.approx(8.0, abs=0.05))
    assert pytest.approx(262.8, abs=0.05) == 196.9 * 2 ** (5 / 12)
    assert note_and_cents(262.83) == ("C4", pytest.approx(8.0, abs=0.05))
    # 2
    assert level_db(0.001, 1) == pytest.approx(-60)
    assert add_levels([56, 56]) == pytest.approx(59, abs=0.05)
    # 3
    assert note_and_cents(5 * 110) == ("C#5", pytest.approx(-13.7, abs=0.05))
    # 6: 220 Hz and 330 Hz repeat together 110 times per second.
    t = np.arange(SR) / SR
    y = np.sin(2 * np.pi * 220 * t) + np.sin(2 * np.pi * 330 * t)
    np.testing.assert_allclose(np.interp(t[:1000] + 1 / 110, t, y), y[:1000], atol=1e-3)
    # 8
    assert (3 / 2) ** 4 / 4 == 81 / 64
    assert cents(81 / 64, 5 / 4) == pytest.approx(21.5, abs=0.05)
    assert 400 - cents(5, 4) == pytest.approx(13.7, abs=0.05)
    assert 4 * (cents(3, 2) - 700) == pytest.approx(7.8, abs=0.05)


def test_exercise_with_a_program_finds_the_notes_of_a_touched_string() -> None:
    names = {m: [note_and_cents(n * 110)[0] for n in range(m, 13, m)] for m in (3, 4)}
    assert names == {3: ["E4", "E5", "B5", "E6"], 4: ["A4", "A5", "E6"]}


def test_a_note_without_its_first_partial_keeps_the_period() -> None:
    # 100 Hz: the period is a whole number of samples, 441.
    y = string_note(100, list(range(2, 9))) * np.exp(2 * np.arange(2 * SR) / SR)
    np.testing.assert_allclose(y[441:4410], y[:3969], atol=1e-9)


def test_exercise_7_writes_the_note_and_the_equal_steps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chapter = (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")
    solution = chapter.split("<summary>Solution to exercise 7</summary>")[1].split("</details>")[0]
    (code,) = re.findall(r"```python\n(.*?)```", solution, re.DOTALL)
    monkeypatch.chdir(tmp_path)
    exec(code, {})
    sizes = {}
    for name in ("pluck", "louder"):
        with wave.open(f"{name}.wav") as f:
            sizes[name] = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2") / 32768
    middle = sizes["pluck"][-2 * SR :]
    # Plucked over fret 12: only odd partials, 110 Hz and not 220 Hz the strongest.
    spectrum = np.abs(np.fft.rfft(middle))
    assert np.argmax(spectrum) == 2 * 110
    assert spectrum[2 * 220] < 0.01 * spectrum[2 * 110]
    peaks = [float(np.max(np.abs(y))) for y in np.split(sizes["louder"], 3)]
    assert peaks == pytest.approx([0.2, 0.4, 0.8], abs=1e-3)


def test_a_note_ends_in_silence_and_not_with_a_click() -> None:
    y = string_note(LOW_E, list(range(1, 13)))
    assert y[-1] == 0
    assert np.max(np.abs(y[-20:])) < 1e-3
    # Before the last 0.05 s nothing changes.
    t = np.arange(2 * SR) / SR
    plain = sum(np.sin(2 * pi * n * LOW_E * t) / n for n in range(1, 13)) * np.exp(-2 * t)
    np.testing.assert_allclose(y[: -SR // 20], plain[: -SR // 20], atol=1e-12)


def test_the_two_loudness_files_go_between_the_same_two_levels() -> None:
    def peaks(name: str) -> list[float]:
        return [float(np.max(np.abs(y))) for y in np.split(sounds()[name], 6)]

    pressure, decibels = peaks("louder-same-pressure"), peaks("louder-same-decibels")
    np.testing.assert_allclose(np.diff(pressure), 0.1, atol=1e-4)
    steps = [level_db(b, a) for a, b in pairwise(decibels)]
    np.testing.assert_allclose(steps, 3.11, atol=0.01)
    assert (decibels[0], decibels[-1]) == pytest.approx((pressure[0], pressure[-1]), abs=1e-4)
    assert level_db(decibels[0], 1) == pytest.approx(-20, abs=0.05)


def test_the_script_writes_every_sound(tmp_path: Path) -> None:
    main(str(tmp_path))
    files = sorted(p.stem for p in tmp_path.glob("*.wav"))
    assert files == sorted(sounds())
    with wave.open(str(tmp_path / "touch.wav")) as f:
        assert f.getframerate() == SR
        assert f.getnframes() == 4 * (2 * SR + SR // 4)
