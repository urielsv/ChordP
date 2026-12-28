"""The numbers printed in chapter 10: the examples by hand, the exercises and the side trips."""

import numpy as np
import pytest
from experiments import (
    bend_share,
    ideal_ratio_mask,
    loudest_sample,
    median_and_mean,
    noise_shares,
    vibrato_share,
)
from kernel_sweep import many_clips, scores
from separation import SR, energy_share, separate
from two_parts import main, strum

from chordp.dsp.hpss import HpssConfig, hpss
from chordp.dsp.istft import noise_gain
from chordp.dsp.median import median_filter
from chordp.dsp.stft import StftConfig, stft
from chordp.dsp.windows import get_window
from debugger.figures.hpss import chord_and_clicks

TONE_AND_CLICK = np.array(
    [
        [1, 1, 6, 1, 1],
        [1, 1, 6, 1, 1],
        [8, 8, 10, 8, 8],
        [1, 1, 6, 1, 1],
        [1, 1, 6, 1, 1],
    ],
    dtype=np.float64,
)


def test_the_spectrogram_by_hand() -> None:
    harmonic = median_filter(TONE_AND_CLICK, 3, axis=1)
    percussive = median_filter(TONE_AND_CLICK, 3, axis=0)
    expected_h = np.ones((5, 5))
    expected_h[2] = 8
    expected_p = np.ones((5, 5))
    expected_p[:, 2] = 6
    np.testing.assert_array_equal(harmonic, expected_h)
    np.testing.assert_array_equal(percussive, expected_p)
    parts = hpss(TONE_AND_CLICK.astype(np.complex128), 1, HpssConfig(3, 3))
    cells = [(2, 0), (0, 2), (2, 2), (0, 0)]  # tone, click, both, noise
    np.testing.assert_allclose(
        [parts.harmonic[c].real for c in cells], [7.88, 0.16, 6.4, 0.5], atol=0.005
    )
    np.testing.assert_allclose(parts.harmonic + parts.percussive, TONE_AND_CLICK)


@pytest.mark.parametrize(
    ("window", "hop", "weights"),
    [
        ("hann", 2, [1.0, 0.5]),
        ("hann", 3, [0.25, 0.25, 1.0]),
        ("rectangular", 4, [1.0, 1.0, 1.0, 1.0]),
        ("hann", 4, [0.0, 0.25, 1.0, 0.25]),
    ],
)
def test_total_weights_of_a_frame_of_4(window: str, hop: int, weights: list[float]) -> None:
    squared = get_window(window, 4) ** 2  # pyright: ignore[reportArgumentType]
    total = np.zeros(hop)
    for start in range(0, 4, hop):
        total[: len(squared[start : start + hop])] += squared[start : start + hop]
    np.testing.assert_allclose(total, weights, atol=1e-12)


@pytest.mark.parametrize(
    ("hop", "gain"), [(512, 0.82), (1024, 1.4), (1536, 4.8), (1792, 19), (2000, 522)]
)
def test_the_table_of_noise_gains(hop: int, gain: float) -> None:
    assert noise_gain(StftConfig(hop_length=hop)) == pytest.approx(gain, rel=0.03)


def test_exercise_1_and_2() -> None:
    row = np.array([2.0, 2, 9, 2, 2, 7, 7, 7])
    np.testing.assert_array_equal(median_filter(row, 3, axis=0), [2, 2, 2, 2, 2, 7, 7, 7])
    h, p = 9.0, 3.0
    assert 12 * h**2 / (h**2 + p**2) == pytest.approx(10.8)
    harmonic = 12 * h**2 / (h**2 + (2 * p) ** 2)
    percussive = 12 * p**2 / (p**2 + (2 * h) ** 2)
    assert (harmonic, percussive, 12 - harmonic - percussive) == pytest.approx(
        (8.31, 0.32, 3.37), abs=0.005
    )


def test_exercise_3d() -> None:
    squared_window = get_window("hann", 4) ** 2
    window = get_window("hann", 4)
    frames = {0: np.array([0.0, 2, 6, 4]), 2: np.array([0.0, 2, 10, 6])}
    added, power = np.zeros(6), np.zeros(6)
    for start, frame in frames.items():
        added[start : start + 4] += window * frame
        power[start : start + 4] += squared_window
    np.testing.assert_allclose(added[1:] / power[1:], [4, 6, 6, 10, 12])


def test_what_the_percussive_panel_holds_besides_the_bursts() -> None:
    tones, clicks = chord_and_clicks(0)
    spec = stft(tones + clicks, SR, StftConfig())
    percussive = np.abs(hpss(spec, SR, HpssConfig()).percussive) ** 2
    frame_times = np.arange(spec.shape[1]) * 512 / SR
    between = (frame_times > 0.35) & (frame_times < 0.55)  # no burst there
    low = np.arange(spec.shape[0]) * SR / 2048 < 700
    assert percussive[low][:, between].sum() / percussive[:, between].sum() > 0.98
    assert percussive[low][:, between].sum() / np.sum(np.abs(spec[low][:, between]) ** 2) < 0.01


def test_the_strum_and_its_parts(tmp_path: pytest.TempPathFactory) -> None:
    y = strum()
    harmonic, percussive = separate(y)
    assert energy_share(harmonic, y) == pytest.approx(0.72, abs=0.005)
    assert energy_share(percussive, y) == pytest.approx(0.11, abs=0.005)
    start, later = slice(0, 4410), slice(11_025, None)
    assert energy_share(percussive[start], y[start]) == pytest.approx(0.14, abs=0.005)
    assert energy_share(percussive[later], y[later]) == pytest.approx(0.001, abs=0.0005)
    main([str(tmp_path)])


@pytest.mark.parametrize(
    ("margin", "shares"), [(1.0, (0.27, 0.25, 0.0)), (3.0, (0.015, 0.013, 0.61))]
)
def test_white_noise(margin: float, shares: tuple[float, float, float]) -> None:
    np.testing.assert_allclose(noise_shares(margin), shares, atol=0.005)


@pytest.mark.parametrize(
    ("rate", "shares"),
    [(4, (0, 0, 0, 0.52)), (10, (0, 0.01, 0.82, 1.0)), (24, (0, 0.79, 1.0, 1.0))],
)
def test_the_table_of_bends(rate: float, shares: tuple[float, ...]) -> None:
    pitches = (196, 1000, 2000, 4000)
    np.testing.assert_allclose([bend_share(f, rate) for f in pitches], shares, atol=0.005)


@pytest.mark.parametrize(
    ("cents", "shares"), [(25, (0, 0, 0, 0)), (50, (0, 0, 0, 0.08)), (100, (0, 0, 0.08, 0.28))]
)
def test_the_table_of_vibratos(cents: float, shares: tuple[float, ...]) -> None:
    pitches = (196, 1000, 2000, 4000)
    np.testing.assert_allclose([vibrato_share(f, cents) for f in pitches], shares, atol=0.005)


def test_exercise_7() -> None:
    shares = [bend_share(2000, rate) for rate in (6, 7, 8, 9)]
    np.testing.assert_allclose(shares, [0.04, 0.22, 0.49, 0.71], atol=0.005)


def test_median_against_mean_and_the_ideal_mask() -> None:
    both = median_and_mean()
    assert both["median"] == pytest.approx((17.7, 5.2), abs=0.05)
    assert both["mean"] == pytest.approx((13.8, 1.4), abs=0.05)
    assert ideal_ratio_mask() == pytest.approx((27.6, 15.2), abs=0.05)


@pytest.mark.parametrize(
    ("kernels", "means"),
    [
        ((9, 31), (12.4, 2.1)),
        ((17, 17), (9.5, -0.8)),
        ((17, 31), (11.3, 1.0)),
        ((31, 31), (10.4, 0.1)),
    ],
)
def test_the_means_over_36_clips(kernels: tuple[int, int], means: tuple[float, float]) -> None:
    clips = many_clips()
    assert len(clips) == 36
    result = np.mean([scores(t, c, HpssConfig(*kernels)) for t, c in clips], axis=0)
    np.testing.assert_allclose(result, means, atol=0.05)


def test_a_large_hop_is_loud() -> None:
    peak, clip_peak = loudest_sample(2000)
    assert peak > 10 * clip_peak
