"""The numbers printed in chapter 04: the example by hand, the text and the exercises."""

import numpy as np
import pytest
from dft_fft import dft_bin, fft_radix2, multiplications_naive, multiplications_radix2, naive_dft

BY_HAND = np.array([3.0, 3.0, -1.0, -1.0])


def average_product(f: float, probe: np.ndarray, t: np.ndarray) -> float:
    return float(np.mean(np.cos(2 * np.pi * f * t) * probe))


def test_the_average_of_a_product_of_two_waves() -> None:
    t = np.arange(10_000) / 10_000  # one second, fine enough to stand in for the integral
    assert average_product(3, np.cos(2 * np.pi * 3 * t), t) == pytest.approx(0.5)
    assert average_product(3, np.cos(2 * np.pi * 5 * t), t) == pytest.approx(0.0, abs=1e-12)
    assert average_product(3, np.sin(2 * np.pi * 3 * t), t) == pytest.approx(0.0, abs=1e-12)


def test_sixteen_samples_give_the_integral_exactly_and_eight_do_not() -> None:
    for n_samples, expected in ((16, 0.0), (8, 0.5)):
        t = np.arange(n_samples) / n_samples
        assert average_product(3, np.cos(2 * np.pi * 3 * t), t) == pytest.approx(0.5)
        probe = np.cos(2 * np.pi * 5 * t)
        assert average_product(3, probe, t) == pytest.approx(expected, abs=1e-12)


def test_example_by_hand() -> None:
    turns = np.arange(4) / 4
    averages = [
        (
            np.mean(BY_HAND * np.cos(2 * np.pi * k * turns)),
            np.mean(BY_HAND * np.sin(2 * np.pi * k * turns)),
        )
        for k in range(3)
    ]
    np.testing.assert_allclose(averages, [(1, 0), (1, 1), (0, 0)], atol=1e-12)
    rebuilt = 1 + 2 * np.cos(2 * np.pi * turns) + 2 * np.sin(2 * np.pi * turns)
    np.testing.assert_allclose(rebuilt, BY_HAND, atol=1e-12)
    one_wave = 1 + 2 * np.sqrt(2) * np.cos(2 * np.pi * (turns - 1 / 8))
    np.testing.assert_allclose(one_wave, BY_HAND, atol=1e-12)


def test_example_by_hand_with_complex_numbers() -> None:
    spectrum = [4, 4 - 4j, 0, 4 + 4j]
    np.testing.assert_allclose([dft_bin(BY_HAND, k) for k in range(4)], spectrum, atol=1e-12)
    np.testing.assert_allclose(naive_dft(BY_HAND), spectrum, atol=1e-12)
    np.testing.assert_allclose(fft_radix2(BY_HAND), spectrum, atol=1e-12)
    np.testing.assert_allclose(fft_radix2(BY_HAND[0::2]), [2, 4], atol=1e-12)
    np.testing.assert_allclose(fft_radix2(BY_HAND[1::2]), [2, 4], atol=1e-12)


def test_a_phasor_is_orthogonal_to_the_probes_of_other_frequencies() -> None:
    n = np.arange(4)
    for m in range(4):
        sums = [dft_bin(np.exp(2j * np.pi * m * n / 4), k) for k in range(4)]
        np.testing.assert_allclose(sums, 4 * np.eye(4)[m], atol=1e-12)


def test_the_inverse_rebuilds_the_samples() -> None:
    n = np.arange(4)
    spectrum = naive_dft(BY_HAND)
    rebuilt = [np.mean(spectrum * np.exp(2j * np.pi * n * m / 4)) for m in range(4)]
    np.testing.assert_allclose(rebuilt, BY_HAND, atol=1e-12)


def test_costs_of_the_table() -> None:
    table = {8: (64, 12), 1024: (1_048_576, 5_120), 65_536: (4_294_967_296, 524_288)}
    for n, costs in table.items():
        assert (multiplications_naive(n), multiplications_radix2(n)) == costs


def test_exercise_1_and_4() -> None:
    x = np.array([1.0, 3.0, 1.0, -1.0])
    np.testing.assert_allclose(naive_dft(x), [4, -4j, 0, 4j], atol=1e-12)
    np.testing.assert_allclose(x, 1 + 2 * np.sin(2 * np.pi * np.arange(4) / 4), atol=1e-12)
    np.testing.assert_allclose(fft_radix2(x[0::2]), [2, 0], atol=1e-12)
    np.testing.assert_allclose(fft_radix2(x[1::2]), [2, 4], atol=1e-12)
    assert multiplications_radix2(4) == 4
    assert multiplications_naive(4) == 16


@pytest.mark.parametrize("phase", [0.0, 0.7, np.pi / 2, 4.0])
def test_exercise_2_the_length_does_not_depend_on_the_phase(phase: float) -> None:
    t = np.arange(10_000) / 10_000
    tone = np.cos(2 * np.pi * 3 * t + phase)
    c = np.mean(tone * np.cos(2 * np.pi * 3 * t))
    s = np.mean(tone * np.sin(2 * np.pi * 3 * t))
    np.testing.assert_allclose([c, s], [np.cos(phase) / 2, -np.sin(phase) / 2], atol=1e-12)
    assert np.hypot(c, s) == pytest.approx(0.5)


def test_exercise_3_reading_the_bins() -> None:
    sr, n = 8000, np.arange(400)
    spectrum = np.abs(naive_dft(0.5 * np.cos(2 * np.pi * 440 * n / sr)))
    np.testing.assert_allclose(spectrum[[22, 378]], 100, atol=1e-9)
    assert np.sum(spectrum > 1e-6) == 2
    e2, f2 = 440 * 2 ** (-29 / 12), 440 * 2 ** (-28 / 12)  # 29 and 28 semitones below A4
    assert [round(e2, 1), round(f2, 1)] == [82.4, 87.3]
    assert 1 / (f2 - e2) == pytest.approx(0.204, abs=5e-4)


def test_exercise_5_the_hidden_waves() -> None:
    rng = np.random.default_rng(59)
    sr, n = 1000, np.arange(500)
    freqs = 2 * rng.integers(5, 200, size=3)
    amps = rng.uniform(0.2, 1.0, size=3)
    x = np.sum(
        [a * np.cos(2 * np.pi * f * n / sr) for f, a in zip(freqs, amps, strict=True)], axis=0
    )
    spectrum = [sum(x * np.exp(-2j * np.pi * k * n / 500)) for k in range(251)]
    found = {2 * k: round(2 * abs(v) / 500, 2) for k, v in enumerate(spectrum) if abs(v) > 1}
    assert found == {238: 0.5, 300: 0.35, 316: 0.29}


def test_exercise_6_a_delay_turns_each_bin_and_keeps_its_length() -> None:
    delayed = naive_dft(np.array([-1.0, 3.0, 3.0, -1.0]))
    np.testing.assert_allclose(delayed, [4, -4 - 4j, 0, -4 + 4j], atol=1e-12)
    k = np.arange(4)
    np.testing.assert_allclose(
        delayed, naive_dft(BY_HAND) * np.exp(-2j * np.pi * k / 4), atol=1e-12
    )


def test_exercise_7_a_tone_between_two_bins_reaches_every_bin() -> None:
    n = np.arange(64)
    on_bin, between = (
        np.abs(naive_dft(np.cos(2 * np.pi * f * n / 64)))[:33] / 64 for f in (3, 3.5)
    )
    assert np.flatnonzero(on_bin > 1e-9).tolist() == [3]
    np.testing.assert_allclose(between[[2, 3, 4, 5]], [0.079, 0.295, 0.339, 0.125], atol=5e-4)
    assert between.min() == pytest.approx(0.016, abs=5e-4)
