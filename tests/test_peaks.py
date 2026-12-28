"""Spectral peaks: how far the parabola lands from known tones, in cents, on two bin spacings."""

import numpy as np
import pytest

from chordp.dsp.stft import RealArray, StftConfig, stft
from chordp.pitch.peaks import PeakConfig, find_peaks, nearest_note
from chordp.synth.signals import sine, sum_of_sines
from chordp.synth.strings import cents_between

SR = 22_050


def _spectrum(y: RealArray, n_fft: int = 8192) -> tuple[RealArray, RealArray]:
    """One centered Hann frame."""
    start = (len(y) - n_fft) // 2
    config = StftConfig(n_fft=n_fft, center=False)
    magnitudes = np.abs(stft(y[start : start + n_fft], SR, config))[:, 0]
    return magnitudes, np.arange(len(magnitudes)) * SR / n_fft


def _worst_error(n_fft: int, f_low: float, f_high: float) -> tuple[float, float]:
    """Largest |error| in cents over 200 tones and phases: with the parabola, and bin only."""
    rng = np.random.default_rng(0)
    refined, raw = [], []
    for f in np.geomspace(f_low, f_high, 200):
        y = sine(f, sr=SR, duration=n_fft / SR, phase=rng.uniform(0, 2 * np.pi))
        magnitudes, freqs = _spectrum(y, n_fft)
        peaks = find_peaks(magnitudes, freqs, PeakConfig(range_db=3.0))
        assert len(peaks.frequencies) == 1
        refined.append(abs(cents_between(peaks.frequencies[0], f)))
        raw.append(abs(cents_between(freqs[np.argmax(magnitudes)], f)))
    return max(refined), max(raw)


@pytest.mark.parametrize(
    ("n_fft", "f_low", "bound"),
    # Low E is the worst case: a bin is a fixed number of Hz, so it spans more cents down there.
    [(8192, 80.0, 1.5), (4096, 80.0, 3.0), (8192, 330.0, 0.35)],
)
def test_the_interpolation_error_is_bounded_in_cents(
    n_fft: int, f_low: float, bound: float
) -> None:
    refined, raw = _worst_error(n_fft, f_low, 1400.0)
    assert refined < bound
    assert raw > 10 * refined


def test_a_parabola_in_log_magnitude_is_found_exactly_on_any_spacing() -> None:
    k = np.arange(20.0)
    magnitudes = np.exp(-0.3 * (k - 7.3) ** 2)
    linear = find_peaks(magnitudes, 100.0 + 5.0 * k, PeakConfig())
    np.testing.assert_allclose(linear.frequencies, [136.5])
    np.testing.assert_allclose(linear.magnitudes, [1.0])
    logarithmic = find_peaks(magnitudes, 100.0 * 2.0 ** (k / 36), PeakConfig())
    assert cents_between(logarithmic.frequencies[0], 100.0 * 2.0 ** (7.3 / 36)) == pytest.approx(
        0.0, abs=0.01
    )


def test_peaks_come_in_frequency_order_and_quiet_ones_are_dropped() -> None:
    y = sum_of_sines([200.0, 500.0, 900.0], [0.1, 1.0, 0.001], sr=SR, duration=0.5)
    magnitudes, freqs = _spectrum(y)
    loud = find_peaks(magnitudes, freqs, PeakConfig(range_db=30.0))
    np.testing.assert_allclose(loud.frequencies, [200.0, 500.0], rtol=1e-3)
    assert loud.magnitudes[0] / loud.magnitudes[1] == pytest.approx(0.1, rel=0.02)
    every = find_peaks(magnitudes, freqs, PeakConfig(range_db=65.0))
    assert any(abs(f - 900.0) < 1.0 for f in every.frequencies)


def test_silence_has_no_peaks() -> None:
    assert len(find_peaks(np.zeros(50), np.arange(50.0), PeakConfig()).frequencies) == 0


@pytest.mark.parametrize(
    ("magnitudes", "freqs", "message"),
    [
        (np.ones(4), np.arange(5.0), "shape"),
        (np.ones((2, 4)), np.arange(4.0), "shape"),
        (-np.ones(4), np.arange(4.0), "negative"),
        (np.full(4, np.nan), np.arange(4.0), "finite"),
        (np.ones(4), np.array([1.0, 3.0, 2.0, 4.0]), "increasing"),
    ],
)
def test_bad_spectra_are_rejected(magnitudes: RealArray, freqs: RealArray, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        find_peaks(magnitudes, freqs, PeakConfig())


def test_the_range_must_be_positive() -> None:
    with pytest.raises(ValueError, match="range_db"):
        PeakConfig(range_db=0.0)


def test_a_frequency_is_a_note_and_its_deviation_in_cents() -> None:
    assert nearest_note(440.0) == (69, 0.0)
    midi, cents = nearest_note(82.4069 * 2 ** (-30 / 1200))
    assert midi == 40
    assert cents == pytest.approx(-30.0, abs=0.01)
