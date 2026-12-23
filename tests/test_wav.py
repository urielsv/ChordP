"""WAV writer: round trip through the stdlib `wave` reader."""

import io
import wave
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from chordp.synth.signals import sine
from chordp.synth.wav import write_wav


def read_back(path: Path) -> tuple[npt.NDArray[np.float64], int]:
    with wave.open(str(path), "rb") as f:
        assert f.getnchannels() == 1
        assert f.getsampwidth() == 2
        sr = f.getframerate()
        raw = f.readframes(f.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0, sr


def test_round_trip_of_a_sine(tmp_path: Path) -> None:
    y = sine(440.0, sr=44100, duration=0.1, amplitude=0.8)
    write_wav(tmp_path / "a.wav", y, sr=44100)
    back, sr = read_back(tmp_path / "a.wav")
    assert sr == 44100
    assert back.shape == y.shape
    np.testing.assert_allclose(back, y, atol=1 / 32768)


@settings(suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    y=arrays(
        np.float64,
        st.integers(min_value=1, max_value=512),
        elements=st.floats(min_value=-1.0, max_value=1.0),
    )
)
def test_round_trip_is_within_quantization(tmp_path: Path, y: npt.NDArray[np.float64]) -> None:
    write_wav(tmp_path / "p.wav", y, sr=8000)
    back, _ = read_back(tmp_path / "p.wav")
    np.testing.assert_allclose(back, y, atol=1 / 32768)


def test_out_of_range_samples_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="range"):
        write_wav(tmp_path / "x.wav", np.array([0.0, 1.5]), sr=8000)


def test_non_1d_input_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="1-D"):
        write_wav(tmp_path / "x.wav", np.zeros((2, 4)), sr=8000)


def test_writes_to_an_in_memory_file_the_same_bytes_as_to_disk(tmp_path: Path) -> None:
    y = sine(440.0, sr=8000, duration=0.05, amplitude=0.5)
    write_wav(tmp_path / "a.wav", y, sr=8000)
    buffer = io.BytesIO()
    write_wav(buffer, y, sr=8000)
    assert buffer.getvalue() == (tmp_path / "a.wav").read_bytes()
