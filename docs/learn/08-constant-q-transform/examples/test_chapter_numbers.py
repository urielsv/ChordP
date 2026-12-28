"""The numbers printed in chapter 08: the examples, the tables, the side trips, the exercises."""

import librosa
import numpy as np
import pytest
from constant_q import cqt_bin, q_factor
from low_thirds import ear_bandwidth, third
from repeated_note import HOP, SR, bin_levels, repeated_note

from chordp.dsp.cqt import (
    KERNEL_THRESHOLD,
    CqtConfig,
    _spectral_kernels,  # pyright: ignore[reportPrivateUsage]
    cqt_direct,
    cqt_frequencies,
    cqt_kernel,
    cqt_window_lengths,
)
from chordp.dsp.stft import RealArray, StftConfig, stft
from chordp.dsp.windows import hann
from chordp.synth.chord import ChordConfig, render_chord
from chordp.synth.signals import sine
from chordp.synth.strings import midi_to_hz

BY_HAND = np.array([1.0, 1, 1, 1, 1, -1, -3, -1])
Q = q_factor(36)


def plain_bin(x: RealArray, f: float) -> complex:
    """The average of the products at 8 samples per second, without a window shape."""
    return complex(np.mean(x * np.exp(-2j * np.pi * f * np.arange(len(x)) / 8)))


def test_example_by_hand() -> None:
    square, burst = np.repeat([1.0, -1.0], 4), np.array([0, 0, 0, 0, 2.0, 0, -2, 0])
    np.testing.assert_array_equal(square + burst, BY_HAND)
    halves = [plain_bin(BY_HAND[:4], 2), plain_bin(BY_HAND[4:], 2)]
    np.testing.assert_allclose(halves, [0, 1], atol=1e-12)
    np.testing.assert_allclose(plain_bin(BY_HAND, 1), -1j * (4 + 2 * 2**0.5) / 8, atol=1e-12)
    np.testing.assert_allclose(plain_bin(BY_HAND, 2), 0.5, atol=1e-12)


def test_where_the_e_strings_fall_in_the_stft() -> None:
    spacing = SR / 2048
    bins = [round(midi_to_hz(m) / spacing, 1) for m in (40, 41, 76, 77)]
    assert bins == [7.7, 8.1, 61.2, 64.9]


@pytest.mark.parametrize(("midi", "wait_ms"), [(40, 204), (76, 25.5)])
def test_a_semitone_needs_the_same_cycles_everywhere(midi: int, wait_ms: float) -> None:
    f, neighbour = midi_to_hz(midi), midi_to_hz(midi + 1)
    wait = 1 / (neighbour - f)
    assert wait * 1000 == pytest.approx(wait_ms, abs=0.1)
    assert f * wait == pytest.approx(16.8, abs=0.05)


def test_window_table() -> None:
    lengths = cqt_window_lengths(SR, CqtConfig()) / SR * 1000
    table = {40: 624, 45: 468, 50: 350, 55: 262, 59: 208, 64: 156, 76: 78, 88: 39}
    assert {m: round(lengths[3 * (m - 36)]) for m in table} == table
    assert pytest.approx(51.4, abs=0.05) == Q


@pytest.mark.parametrize(
    ("b", "window_ms", "low", "high"),
    [(12, 204, -6.1, -5.2), (24, 414, -47, -35), (36, 624, -53, -45), (48, 834, -57.5, -51.5)],
)
def test_leak_into_the_neighbouring_note(b: int, window_ms: int, low: float, high: float) -> None:
    f = midi_to_hz(40)
    assert round(q_factor(b) / f * 1000) == window_ms
    config = CqtConfig(bins_per_octave=b, hop_length=SR)
    levels = np.abs(cqt_direct(sine(f, sr=SR, duration=2.0), SR, config))[:, 1]
    k, semitone = b // 3, b // 12
    for neighbour in (k - semitone, k + semitone):
        assert low < 20 * np.log10(levels[neighbour] / levels[k]) < high


def test_costs_of_both_methods() -> None:
    config = CqtConfig()
    lengths = cqt_window_lengths(SR, config)
    assert (len(lengths), lengths[0], lengths.sum()) == (265, 17_341, 903_813)
    assert lengths[0] * (Q + 1) == pytest.approx(909_000, rel=1e-3)
    assert lengths[:36].sum() / lengths.sum() == pytest.approx(0.5, abs=0.01)
    totals = []
    for fmin, n_fft in ((midi_to_hz(36), 32_768), (midi_to_hz(24), 65_536)):
        size, kernels = _spectral_kernels(SR, CqtConfig(fmin=fmin), KERNEL_THRESHOLD)
        assert size == n_fft
        kept = [len(k.bins) + len(k.mirror_bins) for k in kernels]
        totals.append(sum(kept) + n_fft // 2 * int(np.log2(n_fft)))
        if n_fft == 32_768:
            assert (kept[12], sum(kept)) == (28, 182_326)
    assert [round(t, -3) for t in totals] == [428_000, 890_000]
    lower = cqt_window_lengths(SR, CqtConfig(fmin=midi_to_hz(24)))
    assert round(int(lower.sum()), -3) == 1_813_000


def test_only_the_high_partial_shows_the_strikes() -> None:
    low, high = bin_levels(repeated_note()).values()
    times = np.arange(len(low)) * HOP / SR
    strikes = 0.25 * np.arange(8)
    before = np.abs(times[:, None] - (strikes[1:] - 0.05)).argmin(axis=0)
    after = np.abs(times[:, None] - (strikes[1:] + 0.02)).argmin(axis=0)
    assert np.all(20 * np.log10(high[after] / high[before]) > 20)
    assert np.median(np.abs(20 * np.log10(low[after] / low[before]))) < 3


def test_a_chord_shape_slides() -> None:
    cqts, stfts = [], []
    for fret in (1, 5):
        positions = tuple((s, f + fret) for s, f in enumerate((0, 2, 2, 1, 0, 0)))
        y, _ = render_chord(ChordConfig(positions=positions, strum_ms=0.0), sr=SR, seed=0)
        cqts.append(np.abs(cqt_kernel(y, SR, CqtConfig(hop_length=SR)))[:, 1])
        spec = np.abs(stft(y, SR, StftConfig()))
        stfts.append(spec[:, spec.shape[1] // 2])

    def alike(pair: list[RealArray], shift: int) -> float:
        low, high = pair
        return float(np.corrcoef(low[: len(low) - shift], high[shift:])[0, 1])

    assert alike(cqts, 12) == pytest.approx(0.98, abs=0.01)
    assert max(alike(stfts, s) for s in range(80)) == pytest.approx(0.60, abs=0.01)


def test_pattern_of_the_partials() -> None:
    n = np.arange(1, 9)
    assert np.round(36 * np.log2(n)).tolist() == [0, 36, 57, 72, 84, 93, 101, 108]
    assert np.round(12 * np.log2(n)).tolist() == [0, 12, 19, 24, 28, 31, 34, 36]


def test_the_ear() -> None:
    def place_mm(f: float) -> float:
        return 35 * np.log10(f / 165.4 + 0.88) / 2.1

    assert place_mm(8000) - place_mm(4000) == pytest.approx(4.9, abs=0.05)
    assert place_mm(midi_to_hz(52)) - place_mm(midi_to_hz(40)) == pytest.approx(2.2, abs=0.05)
    assert midi_to_hz(40) / ear_bandwidth(midi_to_hz(40)) == pytest.approx(2.5, abs=0.05)
    w = hann(1024)  # a box as high as the peak that passes the same noise, in DFT bins
    assert len(w) * np.sum(w**2) / np.sum(w) ** 2 == pytest.approx(1.5)
    gaps = {40: (21, 35), 52: (43, 45), 64: (86, 65)}
    for midi, expected in gaps.items():
        low, high = midi_to_hz(midi), midi_to_hz(midi + 4)
        assert (round(high - low), round(ear_bandwidth((low + high) / 2))) == expected
        assert np.abs(third(midi)).max() <= 0.8


def test_double_speed_is_the_same_picture_an_octave_up() -> None:
    y, _ = render_chord(ChordConfig(positions=((0, 0), (1, 2), (2, 2))), sr=2 * SR, seed=0)
    spectrum = np.fft.rfft(y)
    spectrum[int(0.4 * len(spectrum)) :] = 0  # so that every second sample is enough
    slow = np.fft.irfft(spectrum, len(y))
    before = np.abs(cqt_kernel(slow, SR, CqtConfig(hop_length=512)))
    after = np.abs(cqt_kernel(slow[::2], SR, CqtConfig(hop_length=256)))
    n = before.shape[0] - 36
    assert np.abs(before[:n] - after[36:]).max() / before.max() == pytest.approx(0.0033, abs=1e-4)


def test_exercise_1() -> None:
    values = [plain_bin(BY_HAND[i : i + 2], 4) for i in (0, 2, 4, 6)]
    np.testing.assert_allclose(values, [0, 0, 1, -1], atol=1e-12)


def test_exercise_2() -> None:
    assert Q / midi_to_hz(35) == pytest.approx(0.83, abs=0.005)
    q = 0.25 * midi_to_hz(40)
    assert q == pytest.approx(20.6, abs=0.05)
    assert 1 / np.log2(1 + 1 / q) == pytest.approx(14.6, abs=0.05)
    assert q_factor(14) < q < q_factor(15)


def test_exercise_3() -> None:
    pattern = np.round(36 * np.log2([1, 2, 3, 4]))
    peaks = sorted([*(33 + pattern), *(42 + pattern)])
    assert peaks == [33, 42, 69, 78, 90, 99, 105, 114]
    freqs = cqt_frequencies(SR, CqtConfig())
    np.testing.assert_allclose(freqs[[33, 42]], [midi_to_hz(47), midi_to_hz(50)])


def test_exercise_4() -> None:
    rng = np.random.default_rng(51)
    t = np.arange(SR) / SR
    note = rng.integers(0, 11)
    strengths = rng.uniform(0.3, 1.0, size=2)
    c2 = 440 * 2 ** (-33 / 12)
    x = np.sum(
        [a * np.cos(2 * np.pi * c2 * 2 ** ((note + i) / 12) * t) for i, a in enumerate(strengths)],
        axis=0,
    )
    levels = {
        b: np.array([abs(cqt_bin(x, 11_025, c2 * 2 ** (k / b), SR, q_factor(b))) for k in range(b)])
        for b in (36, 12)
    }
    assert note == 4
    np.testing.assert_allclose(levels[36][[12, 15]], [0.26, 0.24], atol=5e-3)
    np.testing.assert_allclose(levels[36][[12, 15]], strengths / 2, atol=5e-3)
    np.testing.assert_allclose(levels[12][3:7], [0.13, 0.15, 0.11, 0.12], atol=5e-3)


def test_exercise_6_and_7() -> None:
    ratio = 45 / (100 / 3)
    assert 36 * np.log2(ratio) == pytest.approx(15.6, abs=0.05)
    assert 180 / ratio == pytest.approx(133, abs=0.5)
    e2, e5 = midi_to_hz(40), midi_to_hz(76)
    gamma = 4 - e2 / Q
    assert gamma == pytest.approx(2.4, abs=0.05)
    window = 1 / (e5 / Q + gamma)
    assert window * 1000 == pytest.approx(66, abs=0.5)
    assert window * e5 == pytest.approx(43, abs=0.5)


def test_librosa_has_another_q_and_the_same_gamma() -> None:
    r = 2 ** (2 / 36)
    q_librosa = (r + 1) / (r - 1)
    assert q_librosa == pytest.approx(51.94, abs=0.005)
    assert pytest.approx(51.44, abs=0.005) == Q
    freqs, gamma = cqt_frequencies(SR, CqtConfig()), 4 - midi_to_hz(40) / Q
    # Without `alpha`, librosa works out its own Q from the spacing of the frequencies.
    lengths, _ = librosa.filters.wavelet_lengths(freqs=freqs, sr=SR, window="hann", gamma=gamma)
    np.testing.assert_allclose(lengths, SR / (freqs / q_librosa + gamma))
    assert lengths[12] / SR * 1000 == pytest.approx(251, abs=0.5)
