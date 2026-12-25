"""STFT stage: the Protocol contract, an A/B test against the oracle, and properties of ours."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from chordp.dsp.stft import Stft, StftConfig, stft
from chordp.dsp.windows import WINDOW_NAMES, WindowName, get_window
from chordp.synth.signals import sum_of_sines
from reference.librosa_stft import librosa_stft

SR = 22_050

# Every implementation of the Stft Protocol. Adding one here adds its contract tests.
IMPLEMENTATIONS: dict[str, Stft] = {"ours": stft, "librosa": librosa_stft}
# The oracles ours is compared with in the A/B test.
ORACLES: dict[str, Stft] = {"librosa": librosa_stft}

# A/B tolerance: max |ours - oracle| / max |oracle| over the whole array. Chapter 06 reports
# the measured value (about 1e-15) and why it is not zero.
AB_RTOL = 1e-10


def _signal(seed: int, n: int = 8000) -> np.ndarray:
    """A seeded mix of a chord-like sum of sines and noise, in float64."""
    rng = np.random.default_rng(seed)
    tones = sum_of_sines(
        [110.0, 220.0, 329.63, 440.0], [1.0, 0.5, 0.4, 0.3], sr=SR, duration=n / SR
    )
    return tones + 0.1 * rng.standard_normal(n)


@pytest.mark.parametrize("name", IMPLEMENTATIONS)
@pytest.mark.parametrize(
    "config",
    [
        StftConfig(),
        StftConfig(n_fft=512, center=False),
        StftConfig(n_fft=256, hop_length=100),
        StftConfig(n_fft=255),
    ],
)
def test_contract_shape_and_dtype(name: str, config: StftConfig) -> None:
    y = _signal(0)
    out = IMPLEMENTATIONS[name](y, SR, config)
    pad = config.n_fft // 2 if config.center else 0
    n_frames = 1 + (len(y) + 2 * pad - config.n_fft) // config.hop
    assert out.shape == (1 + config.n_fft // 2, n_frames)
    assert out.dtype == np.complex128


@pytest.mark.parametrize("oracle", ORACLES)
@pytest.mark.parametrize("center", [True, False])
@pytest.mark.parametrize("window", WINDOW_NAMES)
@pytest.mark.parametrize(
    ("n_fft", "hop_length"),
    [(2048, None), (512, 128), (1024, 300), (1000, 250), (999, 333), (64, 1)],
)
def test_ab_against_oracle(
    oracle: str, center: bool, window: WindowName, n_fft: int, hop_length: int | None
) -> None:
    config = StftConfig(n_fft=n_fft, hop_length=hop_length, window=window, center=center)
    y = _signal(1)
    ours = stft(y, SR, config)
    theirs = ORACLES[oracle](y, SR, config)
    assert ours.shape == theirs.shape
    rel = np.max(np.abs(ours - theirs)) / np.max(np.abs(theirs))
    assert rel < AB_RTOL


def test_default_config() -> None:
    config = StftConfig()
    assert (config.n_fft, config.hop, config.window, config.center) == (2048, 512, "hann", True)
    assert StftConfig(n_fft=1024).hop == 256


def test_config_is_frozen() -> None:
    with pytest.raises(AttributeError):
        StftConfig().n_fft = 1024  # pyright: ignore[reportAttributeAccessIssue]


@pytest.mark.parametrize(
    "kwargs", [{"n_fft": 0}, {"n_fft": -4}, {"hop_length": 0}, {"window": "kaiser"}]
)
def test_invalid_config_raises(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError, match=r"n_fft|hop_length|window"):
        StftConfig(**kwargs)  # pyright: ignore[reportArgumentType]


def test_invalid_input_raises() -> None:
    with pytest.raises(ValueError, match="1-D"):
        stft(np.zeros((2, 4096)), SR, StftConfig())
    with pytest.raises(ValueError, match="sr"):
        stft(np.zeros(4096), 0, StftConfig())
    with pytest.raises(ValueError, match="shorter"):
        stft(np.zeros(100), SR, StftConfig(n_fft=256, center=False))


def test_constant_signal_with_rectangular_window_is_all_dc() -> None:
    config = StftConfig(n_fft=64, window="rectangular", center=False)
    out = stft(np.full(256, 2.0), SR, config)
    np.testing.assert_allclose(out[0].real, 2.0 * 64)
    np.testing.assert_allclose(out[1:], 0.0, atol=1e-12)


def test_center_pads_half_a_frame_of_zeros_on_each_side() -> None:
    y = _signal(2, 1000)
    config = StftConfig(n_fft=128)
    padded = np.concatenate([np.zeros(64), y, np.zeros(64)])
    np.testing.assert_array_equal(
        stft(y, SR, config), stft(padded, SR, StftConfig(n_fft=128, center=False))
    )


@given(
    a=st.floats(-10, 10),
    b=st.floats(-10, 10),
    seed=st.integers(0, 2**32 - 1),
    window=st.sampled_from(WINDOW_NAMES),
    center=st.booleans(),
)
def test_linearity(a: float, b: float, seed: int, window: WindowName, center: bool) -> None:
    rng = np.random.default_rng(seed)
    x1, x2 = rng.standard_normal((2, 700))
    config = StftConfig(n_fft=128, window=window, center=center)
    lhs = stft(a * x1 + b * x2, SR, config)
    rhs = a * stft(x1, SR, config) + b * stft(x2, SR, config)
    scale = max(np.max(np.abs(rhs)), 1.0)
    assert np.max(np.abs(lhs - rhs)) <= 1e-12 * scale


@given(
    seed=st.integers(0, 2**32 - 1),
    n_fft=st.sampled_from([63, 64, 127, 128, 256]),
    window=st.sampled_from(WINDOW_NAMES),
)
def test_parseval_per_frame_with_the_window_applied(
    seed: int, n_fft: int, window: WindowName
) -> None:
    """sum |w x|^2 = (1/N) sum_k |X[k]|^2, with the one-sided bins counted twice but DC/Nyquist."""
    hop = n_fft // 3
    y = np.random.default_rng(seed).standard_normal(4 * n_fft)
    config = StftConfig(n_fft=n_fft, hop_length=hop, window=window, center=False)
    spectra = stft(y, SR, config)
    w = get_window(window, n_fft)
    weights = np.full(spectra.shape[0], 2.0)
    weights[0] = 1.0
    if n_fft % 2 == 0:
        weights[-1] = 1.0  # the Nyquist bin has no mirror image
    for i in range(spectra.shape[1]):
        frame = y[i * hop : i * hop + n_fft] * w
        time_energy = np.sum(frame**2)
        freq_energy = np.sum(weights * np.abs(spectra[:, i]) ** 2) / n_fft
        assert freq_energy == pytest.approx(time_energy, rel=1e-10)


@given(
    n_fft=st.sampled_from([128, 256, 512]),
    bin_=st.integers(2, 60),
    offset=st.floats(-0.45, 0.45),
    phase=st.floats(0, 2 * np.pi),
)
def test_pure_sine_peaks_at_the_nearest_bin(
    n_fft: int, bin_: int, offset: float, phase: float
) -> None:
    freq = (bin_ + offset) * SR / n_fft
    y = sum_of_sines([freq], [1.0], sr=SR, duration=4 * n_fft / SR, phases=[phase])
    out = np.abs(stft(y, SR, StftConfig(n_fft=n_fft, center=False)))
    assert np.all(np.argmax(out, axis=0) == bin_)
