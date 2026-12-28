"""The numbers printed in chapter 02: the example by hand, the text and the exercises."""

from cmath import exp, pi
from math import degrees, factorial, radians, sqrt

import numpy as np
import pytest
from phasor_tools import SR, add_waves, average_turning, two_tones


def test_example_by_hand() -> None:
    amplitude, phase = add_waves([(3, 0), (4, -pi / 2)])
    assert amplitude == pytest.approx(5)
    assert degrees(phase) == pytest.approx(-53.13, abs=0.005)
    theta = np.arange(4) * pi / 2
    values = 3 * np.cos(theta) + 4 * np.cos(theta - pi / 2)
    np.testing.assert_allclose(values, [3, 4, -3, -4], atol=1e-12)
    np.testing.assert_allclose(5 * np.cos(theta + phase), values, atol=1e-12)


def test_products() -> None:
    z, w = 2 + 1j, 1 + 2j
    assert w * z == 5j
    assert abs(z) * abs(w) == pytest.approx(5)
    assert degrees(np.angle(z)) == pytest.approx(26.57, abs=0.005)
    assert degrees(np.angle(w)) == pytest.approx(63.43, abs=0.005)


def test_the_series_at_two_radians() -> None:
    terms = np.cumprod(np.concatenate([[1], 2j / np.arange(1, 12)]))
    np.testing.assert_allclose(terms[:5], [1, 2j, -2, -4j / 3, 2 / 3])
    assert complex(np.sum(terms)) == pytest.approx(exp(2j), abs=1e-4)
    assert exp(2j) == pytest.approx(-0.416 + 0.909j, abs=5e-4)
    assert degrees(2) == pytest.approx(114.6, abs=0.05)


def test_the_average_of_a_turning_point() -> None:
    for samples in (2, 3, 5, 64):
        assert abs(average_turning(1, samples)) < 1e-12
    assert abs(average_turning(5, 5)) == pytest.approx(1)
    assert abs(average_turning(7, 5)) < 1e-12
    # Half a turn, with enough samples to stand in for the integral.
    assert abs(average_turning(0.5, 100_000)) == pytest.approx(2 / pi, abs=1e-4)
    assert 2 / pi == pytest.approx(0.637, abs=5e-4)
    assert abs(average_turning(10.5, 100_000)) == pytest.approx(2 / (21 * pi), abs=1e-4)
    assert 2 / (21 * pi) == pytest.approx(0.030, abs=5e-4)


def test_beats_and_tuning() -> None:
    low_e = 440 * 2 ** (-29 / 12)
    assert 3 * 110 - 4 * low_e == pytest.approx(0.372, abs=5e-4)
    assert 1 / (3 * 110 - 4 * low_e) == pytest.approx(2.7, abs=0.05)
    # 6 Hz apart: silence every 1/6 s, first at 1/12 s.
    t = 1 / 12
    assert abs(exp(2j * pi * 110 * t) + exp(2j * pi * 116 * t)) == pytest.approx(0, abs=1e-12)
    y = two_tones(440, 444)
    assert np.max(np.abs(y)) <= 0.8
    # 4 Hz apart: the first silence is at 1/8 s.
    around = slice(round(0.123 * SR), round(0.127 * SR))
    assert np.max(np.abs(y[around])) < 0.03


def test_tremolo_makes_three_tones() -> None:
    t = np.arange(SR) / SR
    tremolo = (1 + 0.5 * np.cos(2 * pi * 5 * t)) * np.cos(2 * pi * 440 * t)
    tones = sum(a * np.cos(2 * pi * f * t) for a, f in ((0.25, 435), (1, 440), (0.25, 445)))
    np.testing.assert_allclose(tremolo, tones, atol=1e-9)


def test_bombelli() -> None:
    assert pytest.approx(2 + 11j) == (2 + 1j) ** 3
    assert (2 + 1j) ** 2 == 3 + 4j
    assert 4**3 == 15 * 4 + 4
    assert 11**2 == 121


def test_humbucker() -> None:
    # The string adds and the hum cancels; a hum 5% unequal is 26 dB down.
    assert 20 * np.log10(0.05) == pytest.approx(-26, abs=0.05)
    assert 20 * np.log10(2) == pytest.approx(6.02, abs=0.005)


def test_exercises() -> None:
    # 1
    assert (3 + 4j) * 1j == -4 + 3j
    assert (1 + 1j) * (1 + 1j) == 2j
    # 2
    amplitude, phase = add_waves([(1, 0), (1, radians(-120))])
    assert (amplitude, degrees(phase)) == pytest.approx((1, -60))
    for waves_around in (3, 7):
        assert abs(sum(exp(2j * pi * k / waves_around) for k in range(waves_around))) < 1e-12
    # 3: the derivative of the series, term by term, is i times the series.
    series = np.array([1j**n / factorial(n) for n in range(20)])
    derivative = series[1:] * np.arange(1, 20)
    np.testing.assert_allclose(derivative, 1j * series[:-1], atol=1e-15)
    # 4
    np.testing.assert_allclose(
        np.sin(0.7 + 0.4), np.sin(0.7) * np.cos(0.4) + np.cos(0.7) * np.sin(0.4)
    )
    # 6
    waves = [(1.0, 0.3), (0.8, 2.1), (0.5, -1.2)]
    amplitude, phase = add_waves(waves)
    assert (amplitude, phase) == pytest.approx((0.898, 0.617), abs=5e-4)
    # 7
    lengths = [abs(average_turning(turns, 8)) for turns in range(17)]
    np.testing.assert_allclose(lengths, [1, *[0] * 7, 1, *[0] * 7, 1], atol=1e-12)
    # 8: a copy that arrives 1 ms late
    f = np.array([0, 250, 500, 1000, 1500])
    lengths = np.abs(1 + np.exp(-2j * pi * f * 0.001))
    np.testing.assert_allclose(lengths, [2, sqrt(2), 0, 2, 0], atol=1e-12)
