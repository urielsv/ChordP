"""Test signals: frequency, amplitude, length and aliasing, checked through the public API."""

import numpy as np
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from chordp.synth.signals import alias_frequency, num_samples, sine, sum_of_sines

# A 1 s window at an integer sr puts every integer frequency exactly on an FFT bin.
SRS = st.sampled_from([200, 1000, 8000, 44100])


@given(sr=SRS, duration=st.floats(min_value=0.0, max_value=2.0))
def test_length_is_sr_times_duration(sr: int, duration: float) -> None:
    y = sine(100.0, sr=sr, duration=duration)
    assert y.shape == (num_samples(sr, duration),)
    assert abs(len(y) - sr * duration) <= 0.5
    assert y.dtype == np.float64


@given(sr=SRS, data=st.data())
def test_peak_bin_is_the_frequency(sr: int, data: st.DataObject) -> None:
    f = data.draw(st.integers(min_value=1, max_value=sr // 2 - 1))
    y = sine(float(f), sr=sr, duration=1.0)
    assert int(np.argmax(np.abs(np.fft.rfft(y)))) == f


@given(
    sr=SRS,
    amplitude=st.floats(min_value=0.0, max_value=1.0),
    phase=st.floats(min_value=0.0, max_value=2 * np.pi),
    data=st.data(),
)
def test_amplitude_is_the_spectral_peak(
    sr: int, amplitude: float, phase: float, data: st.DataObject
) -> None:
    f = data.draw(st.integers(min_value=1, max_value=sr // 2 - 1))
    y = sine(float(f), sr=sr, duration=1.0, amplitude=amplitude, phase=phase)
    assert 2 * np.abs(np.fft.rfft(y)[f]) / len(y) == pytest.approx(amplitude, abs=1e-9)
    assert np.max(np.abs(y)) <= amplitude + 1e-12


@given(sr=SRS, data=st.data())
def test_tone_above_nyquist_has_the_alias_frequency(sr: int, data: st.DataObject) -> None:
    f = data.draw(st.integers(min_value=sr // 2 + 1, max_value=5 * sr))
    alias = abs(alias_frequency(float(f), sr))
    assume(0 < alias < sr / 2)
    y = sine(float(f), sr=sr, duration=1.0)
    assert int(np.argmax(np.abs(np.fft.rfft(y)))) == round(alias)


@given(
    sr=SRS,
    f=st.floats(min_value=0.0, max_value=5.0, exclude_max=True),
    phase=st.floats(min_value=0.0, max_value=2 * np.pi),
)
def test_alias_samples_are_identical_to_the_tone(sr: int, f: float, phase: float) -> None:
    freq = f * sr
    y = sine(freq, sr=sr, duration=0.05, phase=phase)
    y_alias = sine(alias_frequency(freq, sr), sr=sr, duration=0.05, phase=phase)
    np.testing.assert_allclose(y, y_alias, atol=1e-8)


@given(freq=st.floats(min_value=0.0, max_value=1e5), sr=SRS)
def test_alias_frequency_is_within_nyquist(freq: float, sr: int) -> None:
    assert abs(alias_frequency(freq, sr)) <= sr / 2 + 1e-9


def test_alias_frequency_known_values() -> None:
    assert alias_frequency(3.0, 10) == pytest.approx(3.0)
    assert alias_frequency(8.0, 10) == pytest.approx(-2.0)
    assert alias_frequency(12.0, 10) == pytest.approx(2.0)


def test_sum_of_sines_is_the_sum_of_its_parts() -> None:
    parts = [(220.0, 0.5), (330.0, 0.25)]
    y = sum_of_sines([f for f, _ in parts], [a for _, a in parts], sr=8000, duration=0.1)
    expected = sum(sine(f, sr=8000, duration=0.1, amplitude=a) for f, a in parts)
    np.testing.assert_allclose(y, expected, atol=1e-12)


def test_sum_of_sines_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="amplitudes"):
        sum_of_sines([100.0, 200.0], [1.0], sr=8000, duration=0.1)


@pytest.mark.parametrize(("sr", "duration"), [(0, 1.0), (-1, 1.0), (8000, -0.1)])
def test_invalid_sr_or_duration_raises(sr: int, duration: float) -> None:
    with pytest.raises(ValueError, match=r"positive|negative"):
        sine(100.0, sr=sr, duration=duration)
