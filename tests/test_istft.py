"""Inverse STFT stage: round trip, invertibility, edges and the A/B test against the oracle."""

import warnings

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from chordp.dsp.istft import Istft, istft, noise_gain
from chordp.dsp.stft import StftConfig, stft
from chordp.dsp.windows import WINDOW_NAMES, WindowName
from reference.librosa_istft import librosa_istft

SR = 22_050
IMPLEMENTATIONS: dict[str, Istft] = {"ours": istft, "librosa": librosa_istft}
ORACLES: dict[str, Istft] = {"librosa": librosa_istft}

# Max |ours - oracle| with a unit-variance input. Both are float64 overlap-adds of the same
# FFT family, so only rounding differs (measured below 1e-14).
AB_ATOL = 1e-10


def _noise(seed: int, n: int = 4000) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(n)


@pytest.mark.parametrize("name", IMPLEMENTATIONS)
@pytest.mark.parametrize("n_fft", [256, 255])
def test_round_trip_keeps_every_sample_edges_included(name: str, n_fft: int) -> None:
    y = _noise(0, 1001)
    config = StftConfig(n_fft=n_fft, hop_length=n_fft // 4)
    out = IMPLEMENTATIONS[name](stft(y, SR, config), SR, config, len(y))
    assert out.dtype == np.float64
    np.testing.assert_allclose(out, y, atol=1e-12)


@given(
    seed=st.integers(0, 2**32 - 1),
    n=st.integers(1, 1500),
    n_fft=st.sampled_from([2, 16, 63, 64, 255, 256]),
    hop_fraction=st.floats(0.0, 1.0),
    window=st.sampled_from(WINDOW_NAMES),
)
def test_round_trip_for_any_hop_up_to_half_a_frame(
    seed: int, n: int, n_fft: int, hop_fraction: float, window: WindowName
) -> None:
    hop = max(1, int(hop_fraction * (n_fft // 2)))
    y = _noise(seed, n)
    config = StftConfig(n_fft=n_fft, hop_length=hop, window=window)
    out = istft(stft(y, SR, config), SR, config, len(y))
    np.testing.assert_allclose(out, y, atol=1e-9)


@pytest.mark.parametrize("window", ["rectangular", "hamming"])
def test_windows_without_zeros_invert_with_no_overlap(window: WindowName) -> None:
    y = _noise(1, 640)
    config = StftConfig(n_fft=64, hop_length=64, window=window, center=False)
    np.testing.assert_allclose(istft(stft(y, SR, config), SR, config), y, atol=1e-12)


@pytest.mark.parametrize("window", ["hann", "blackman"])
def test_a_window_starting_at_zero_cannot_invert_without_overlap(window: WindowName) -> None:
    config = StftConfig(n_fft=64, hop_length=64, window=window)
    with pytest.raises(ValueError, match="cannot be inverted"):
        istft(stft(_noise(2, 640), SR, config), SR, config)


@pytest.mark.parametrize("window", WINDOW_NAMES)
def test_a_hop_longer_than_the_frame_leaves_gaps(window: WindowName) -> None:
    config = StftConfig(n_fft=64, hop_length=65, window=window)
    with pytest.raises(ValueError, match="cannot be inverted"):
        istft(stft(_noise(3, 640), SR, config), SR, config)


@pytest.mark.parametrize("window", ["hann", "blackman"])
def test_without_center_padding_the_first_sample_is_lost(window: WindowName) -> None:
    config = StftConfig(n_fft=64, window=window, center=False)
    with pytest.raises(ValueError, match="sample 0"):
        istft(stft(_noise(4, 640), SR, config), SR, config)


def test_a_length_the_frames_do_not_reach_is_refused() -> None:
    config = StftConfig(n_fft=64, window="hamming", center=False)
    spec = stft(_noise(5, 70), SR, config)  # one frame: samples 64..69 are in none
    with pytest.raises(ValueError, match="sample 64"):
        istft(spec, SR, config, 70)


def test_default_length_is_what_the_frames_cover() -> None:
    y = _noise(6, 1000)
    config = StftConfig(n_fft=256, hop_length=64)
    out = istft(stft(y, SR, config), SR, config)
    assert len(out) == 64 * (1000 // 64)
    np.testing.assert_allclose(out, y[: len(out)], atol=1e-12)


def test_silence_gives_silence_without_warnings() -> None:
    config = StftConfig(n_fft=64)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = istft(stft(np.zeros(500), SR, config), SR, config, 500)
    np.testing.assert_array_equal(out, np.zeros(500))


# Without center padding Hann and Blackman lose sample 0, so there is nothing to compare there.
WINDOWS_AND_CENTER = [
    (window, center)
    for window in WINDOW_NAMES
    for center in (True, False)
    if center or window in ("rectangular", "hamming")
]


@pytest.mark.parametrize("oracle", ORACLES)
@pytest.mark.parametrize(("window", "center"), WINDOWS_AND_CENTER)
@pytest.mark.parametrize(("n_fft", "hop"), [(2048, 512), (512, 128), (1000, 250), (999, 333)])
def test_ab_against_oracle_on_a_modified_spectrogram(
    oracle: str, center: bool, window: WindowName, n_fft: int, hop: int
) -> None:
    config = StftConfig(n_fft=n_fft, hop_length=hop, window=window, center=center)
    y = _noise(7, 8000)
    spec = stft(y, SR, config)
    # A random real mask: no signal has this STFT, so both must pick the same best one.
    spec = spec * np.random.default_rng(8).uniform(size=spec.shape)
    length = len(y) if center else n_fft + hop * (spec.shape[1] - 1)
    ours = istft(spec, SR, config, length)
    theirs = ORACLES[oracle](spec, SR, config, length)
    np.testing.assert_allclose(ours, theirs, atol=AB_ATOL)


@pytest.mark.parametrize("window", ["hann", "blackman"])
def test_a_nearly_singular_setting_is_still_inverted(window: WindowName) -> None:
    """At hop = n_fft - 1 one sample per frame sits only under w[1], the smallest real value."""
    config = StftConfig(n_fft=8192, hop_length=8191, window=window)
    y = _noise(11, 20_000)
    out = istft(stft(y, SR, config), SR, config, 16_382)  # what the three frames cover
    np.testing.assert_allclose(out, y[:16_382], atol=1e-6)


@pytest.mark.parametrize(
    ("hop", "gain"), [(512, 0.816), (1024, 1.414), (1536, 4.83), (1792, 18.58), (2000, 522)]
)
def test_noise_gain_of_a_hann_frame_of_2048(hop: int, gain: float) -> None:
    assert noise_gain(StftConfig(n_fft=2048, hop_length=hop)) == pytest.approx(gain, rel=1e-3)


def test_noise_gain_is_infinite_where_nothing_can_be_inverted() -> None:
    assert noise_gain(StftConfig(n_fft=64, hop_length=64)) == np.inf
    assert noise_gain(StftConfig(n_fft=64, hop_length=65, window="rectangular")) == np.inf


def test_noise_gain_is_what_noise_in_the_frames_gets() -> None:
    """Noise added to every frame comes out `gain` times as large at the worst sample."""
    config = StftConfig(n_fft=256, hop_length=224)
    rng = np.random.default_rng(12)
    frames = 400
    noise = np.stack([np.fft.rfft(rng.standard_normal(256)) for _ in range(frames)], axis=1)
    out = istft(noise, SR, config)
    rms_at_position = np.sqrt(np.mean(out[: 224 * (frames - 2)].reshape(-1, 224) ** 2, axis=0))
    assert rms_at_position.max() == pytest.approx(noise_gain(config), rel=0.1)


def test_it_is_the_least_squares_inverse() -> None:
    """For a spectrogram no signal has, nudging the result moves its STFT further away."""
    config = StftConfig(n_fft=64, hop_length=16, center=False, window="hamming")
    rng = np.random.default_rng(9)
    spec = stft(_noise(9, 320), SR, config)
    spec = spec * rng.uniform(size=spec.shape)
    best = istft(spec, SR, config)
    weights = np.full((spec.shape[0], 1), 2.0)  # the one-sided bins stand for two
    weights[[0, -1]] = 1.0

    def distance(y: np.ndarray) -> float:
        return float(np.sum(weights * np.abs(stft(y, SR, config) - spec) ** 2))

    for _ in range(20):
        assert distance(best) < distance(best + 1e-3 * rng.standard_normal(len(best)))


def test_invalid_input_raises() -> None:
    config = StftConfig(n_fft=64)
    spec = stft(_noise(10, 640), SR, config)
    with pytest.raises(ValueError, match="sr"):
        istft(spec, 0, config)
    with pytest.raises(ValueError, match="33 rows"):
        istft(spec[:-1], SR, config)
    with pytest.raises(ValueError, match="length"):
        istft(spec, SR, config, -1)
