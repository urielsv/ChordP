"""The WAV files of chapter 08 have no clicks of their own: only the strikes may jump."""

from collections.abc import Callable

import numpy as np
import pytest
from low_thirds import low_thirds
from repeated_note import listening_clip, repeated_note

from chordp.dsp.stft import RealArray

SR = 22_050


def loudest_near(y: RealArray, sample: int) -> float:
    """The largest magnitude within 5 samples (0.2 ms) of `sample`."""
    return float(np.abs(y[max(0, sample - 5) : sample + 5]).max())


@pytest.mark.parametrize(("make", "parts"), [(low_thirds, 3), (listening_clip, 3)])
def test_every_part_starts_and_ends_near_silence(make: Callable[[], RealArray], parts: int) -> None:
    y = make()
    for join in np.arange(parts + 1) * (len(y) // parts):
        assert loudest_near(y, int(join)) < 0.05
    assert np.abs(y).max() <= 0.8


def test_the_strikes_stay_sharp() -> None:
    strike = len(repeated_note()) // 8
    raw, heard = repeated_note(), listening_clip()[: 8 * strike]
    inside = slice(strike // 2, -strike // 2)
    scale = 0.8 / np.abs(raw).max()
    np.testing.assert_allclose(heard[inside], scale * raw[inside], atol=1e-12)
