"""CQT stage: the contract, fast against direct, the A/B against the oracle, and its properties."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from chordp.dsp.cqt import (
    C2_HZ,
    Cqt,
    CqtConfig,
    cqt_direct,
    cqt_frequencies,
    cqt_kernel,
    cqt_window_lengths,
)
from chordp.dsp.windows import WINDOW_NAMES, WindowName, get_window
from chordp.synth.signals import sine, sum_of_sines
from chordp.synth.strings import midi_to_hz
from reference.librosa_cqt import librosa_cqt

SR = 22_050

# librosa's recursion reaches rates at which a short test clip is shorter than one FFT. It pads.
pytestmark = pytest.mark.filterwarnings("ignore:n_fft=.* is too large:UserWarning")

# Every implementation of the Cqt Protocol. Adding one here adds its contract tests.
IMPLEMENTATIONS: dict[str, Cqt] = {
    "direct": cqt_direct,
    "kernel": cqt_kernel,
    "librosa": librosa_cqt,
}
OURS: dict[str, Cqt] = {"direct": cqt_direct, "kernel": cqt_kernel}

# All tolerances are max |a - b| / max |b| over the whole array. "Measured" is the worst of a
# chord and four seeds of white noise.
#
# Fast against direct: the kernels drop spectrum values more than 60 dB below each kernel's peak.
# Measured: 1.3e-3 for Hann and Blackman, 7.6e-3 for the two windows that jump at their ends,
# whose side lobes fall off slowly and leave more below the threshold.
KERNEL_RTOL: dict[WindowName, float] = {
    "rectangular": 1.5e-2,
    "hann": 3e-3,
    "hamming": 1.5e-2,
    "blackman": 3e-3,
}
# Against librosa with an even hop: it halves the sample rate on the way down the octaves, so its
# windows are rounded and centered on the grid of the lower rate. Measured on the signal of the
# test: 5.9e-3 to 6.3e-3 for the windows that are small at their ends, 3.7e-2 for rectangular,
# which also differs without downsampling (see `_like_librosa`).
AB_RTOL: dict[WindowName, float] = {
    "rectangular": 0.08,
    "hann": 2e-2,
    "hamming": 2e-2,
    "blackman": 2e-2,
}
# With an odd hop librosa cannot halve it, so it never downsamples. Measured on noise, away from
# Nyquist: 5.0e-5.
AB_RTOL_NO_DOWNSAMPLING = 2e-4


def _signal(seed: int, n: int = 22_050) -> np.ndarray:
    """A seeded mix of a chord-like sum of sines and noise, in float64."""
    rng = np.random.default_rng(seed)
    tones = sum_of_sines(
        [110.0, 220.0, 329.63, 440.0], [1.0, 0.5, 0.4, 0.3], sr=SR, duration=n / SR
    )
    return tones + 0.1 * rng.standard_normal(n)


def _error(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


# --- The bins ---


def test_default_config_is_36_bins_per_octave_from_c2() -> None:
    config = CqtConfig()
    assert (config.bins_per_octave, config.hop_length, config.window) == (36, 512, "hann")
    assert config.fmin == pytest.approx(65.4064, abs=1e-4)
    f = cqt_frequencies(SR, config)
    # Three bins per semitone: E2 is 4 semitones above C2, A4 is 33.
    assert f[12] == pytest.approx(midi_to_hz(40))
    assert f[99] == pytest.approx(440.0)


def test_the_window_at_low_e_lasts_0_62_s() -> None:
    """The number in the spec (#47): the price of resolving a third of a semitone at 82 Hz."""
    assert cqt_window_lengths(SR, CqtConfig())[12] / SR == pytest.approx(0.624, abs=1e-3)


@pytest.mark.parametrize("bins_per_octave", [12, 24, 36, 48])
def test_every_window_holds_the_same_number_of_cycles(bins_per_octave: int) -> None:
    config = CqtConfig(bins_per_octave=bins_per_octave)
    lengths = cqt_window_lengths(SR, config)
    cycles = lengths * cqt_frequencies(SR, config) / SR
    # Q cycles, but for rounding to an odd number of samples (at most one sample off).
    one_sample = cqt_frequencies(SR, config) / SR
    assert np.all(np.abs(cycles - 1 / (2 ** (1 / bins_per_octave) - 1)) <= one_sample)
    assert np.all(lengths % 2 == 1)


@pytest.mark.parametrize(("window", "n_bins"), [("rectangular", 266), ("hann", 265)])
def test_the_last_bin_has_its_whole_main_lobe_below_nyquist(
    window: WindowName, n_bins: int
) -> None:
    config = CqtConfig(window=window)
    assert len(cqt_frequencies(SR, config)) == n_bins
    asked = CqtConfig(window=window, n_bins=267)  # the last center below 11 025 Hz
    assert len(cqt_frequencies(SR, asked)) == 267


def test_config_is_frozen() -> None:
    with pytest.raises(AttributeError):
        CqtConfig().fmin = 100.0  # pyright: ignore[reportAttributeAccessIssue]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"fmin": 0.0},
        {"fmin": float("nan")},
        {"bins_per_octave": 0},
        {"n_bins": 0},
        {"hop_length": 0},
        {"window": "kaiser"},
    ],
)
def test_invalid_config_raises(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError, match=next(iter(kwargs))):
        CqtConfig(**kwargs)  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize("config", [CqtConfig(n_bins=268), CqtConfig(fmin=11_000.0)])
def test_bins_beyond_nyquist_raise(config: CqtConfig) -> None:
    with pytest.raises(ValueError, match="Nyquist"):
        cqt_frequencies(SR, config)


# --- The contract ---


@pytest.mark.parametrize("name", IMPLEMENTATIONS)
@pytest.mark.parametrize(
    ("config", "n"),
    [
        (CqtConfig(), 22_050),
        (CqtConfig(hop_length=300, n_bins=60), 8_000),
        (CqtConfig(bins_per_octave=12, fmin=110.0, n_bins=1), 8_000),
        (CqtConfig(n_bins=40), 1_023),  # shorter than every window, and an odd length
    ],
)
def test_contract_shape_and_dtype(name: str, config: CqtConfig, n: int) -> None:
    out = IMPLEMENTATIONS[name](_signal(0, n), SR, config)
    assert out.shape == (len(cqt_frequencies(SR, config)), 1 + n // config.hop_length)
    assert out.dtype == np.complex128


@pytest.mark.parametrize("name", OURS)
def test_invalid_input_raises(name: str) -> None:
    with pytest.raises(ValueError, match="1-D"):
        OURS[name](np.zeros((2, 4096)), SR, CqtConfig())
    with pytest.raises(ValueError, match="empty"):
        OURS[name](np.zeros(0), SR, CqtConfig())
    with pytest.raises(ValueError, match="sr"):
        OURS[name](np.zeros(4096), 0, CqtConfig())


# --- Normalization ---


# How far from A / 2 a sine on a bin may read, far from Nyquist and at the last default bin. There
# the side lobes of the two windows that jump at their ends still catch the mirror image.
HALF_RTOL: dict[WindowName, tuple[float, float]] = {
    "rectangular": (2e-2, 0.12),
    "hann": (3e-3, 3e-3),
    "hamming": (3e-3, 1e-2),
    "blackman": (3e-3, 3e-3),
}


@pytest.mark.parametrize("name", IMPLEMENTATIONS)
@pytest.mark.parametrize("window", WINDOW_NAMES)
def test_a_sine_on_a_bin_reads_half_its_amplitude(name: str, window: WindowName) -> None:
    """The bin is a weighted mean, so its value does not depend on the window's length.

    The other half of the amplitude is at the negative frequency, as in the DFT.
    """
    config = CqtConfig(window=window, hop_length=SR)  # the middle frame of three is enough
    freqs = cqt_frequencies(SR, config)
    far, last = HALF_RTOL[window]
    for bin_, rtol in {0: far, 12: far, 99: far, 200: far, len(freqs) - 1: last}.items():
        y = sine(freqs[bin_], sr=SR, duration=2.0, amplitude=0.8)
        out = IMPLEMENTATIONS[name](y, SR, config)
        assert abs(out[bin_, 1]) == pytest.approx(0.4, rel=rtol), bin_


def test_librosas_own_scale_is_ours_times_the_root_of_the_window_length() -> None:
    import librosa

    config = CqtConfig(n_bins=120)
    y = _signal(5)
    f = cqt_frequencies(SR, config)
    # librosa's Q is 1 % above Brown's; filter_scale takes it back.
    r = 2 ** (2 / 36)
    filter_scale = config.q * (r - 1) / (r + 1)
    raw = librosa.cqt(
        y, sr=SR, hop_length=512, fmin=C2_HZ, n_bins=120, bins_per_octave=36,
        filter_scale=filter_scale, dtype=np.complex128,
    )  # fmt: skip
    expected = cqt_direct(y, SR, config) * np.sqrt(config.q * SR / f)[:, None]
    assert _error(raw, expected) < AB_RTOL["hann"]


# --- Fast against direct ---


@pytest.mark.parametrize("window", WINDOW_NAMES)
@pytest.mark.parametrize("bins_per_octave", [12, 36, 48])
def test_kernel_matches_direct(window: WindowName, bins_per_octave: int) -> None:
    config = CqtConfig(window=window, bins_per_octave=bins_per_octave)
    y = np.random.default_rng(3).standard_normal(22_050)
    assert _error(cqt_kernel(y, SR, config), cqt_direct(y, SR, config)) < KERNEL_RTOL[window]


def test_kernel_without_a_threshold_is_exact_up_to_nyquist() -> None:
    """Parseval's identity: all of the error comes from the values that are dropped."""
    y = np.random.default_rng(4).standard_normal(6_000)
    config = CqtConfig(fmin=2_000.0, n_bins=88)  # the last center is just below 11 025 Hz
    assert _error(cqt_kernel(y, SR, config, threshold=0.0), cqt_direct(y, SR, config)) < 1e-12


def test_kernel_error_grows_with_the_threshold() -> None:
    y = _signal(6)
    exact = cqt_direct(y, SR, CqtConfig())
    errors = [
        _error(cqt_kernel(y, SR, CqtConfig(), threshold=t), exact) for t in (1e-4, 1e-3, 1e-2, 1e-1)
    ]
    assert errors == sorted(errors)
    assert errors[0] < 5e-4


def test_a_clip_longer_than_a_block_of_frames_is_the_same_in_every_block() -> None:
    config = CqtConfig(fmin=440.0, n_bins=36, hop_length=16)
    y = _signal(7, 8_000)  # 501 frames
    assert _error(cqt_kernel(y, SR, config), cqt_direct(y, SR, config)) < KERNEL_RTOL["hann"]


# --- A/B against librosa ---


@pytest.mark.parametrize("ours", OURS)
@pytest.mark.parametrize(
    "config",
    [
        CqtConfig(),
        CqtConfig(bins_per_octave=12),
        CqtConfig(bins_per_octave=48, hop_length=256),
        *[CqtConfig(window=w) for w in WINDOW_NAMES if w != "hann"],
        CqtConfig(n_bins=100, hop_length=1024),  # librosa also downsamples before it starts
    ],
)
def test_ab_against_librosa(ours: str, config: CqtConfig) -> None:
    y = _signal(1)
    assert _error(OURS[ours](y, SR, config), librosa_cqt(y, SR, config)) < AB_RTOL[config.window]


def test_ab_without_downsampling_is_far_closer() -> None:
    """The evidence that downsampling causes the difference: an odd hop turns it off."""
    y = np.random.default_rng(1).standard_normal(22_050)
    odd = CqtConfig(hop_length=511, n_bins=252)
    even = CqtConfig(hop_length=512, n_bins=252)
    assert _error(cqt_direct(y, SR, odd), librosa_cqt(y, SR, odd)) < AB_RTOL_NO_DOWNSAMPLING
    assert _error(cqt_direct(y, SR, even), librosa_cqt(y, SR, even)) > 1e-3


def _like_librosa(y: np.ndarray, config: CqtConfig) -> np.ndarray:
    """The definition with librosa's two other habits, for a hop that it cannot halve.

    The first sample of the window is moved to its other end, and the kernel keeps only its
    non-negative frequencies, on the FFT size that librosa picks for each octave (from the top).
    """
    freqs, lengths = cqt_frequencies(SR, config), cqt_window_lengths(SR, config)
    hop, b = config.hop_length, config.bins_per_octave
    out = np.empty((len(freqs), 1 + len(y) // hop), dtype=np.complex128)
    for top in range(len(freqs), 0, -b):
        octave = range(max(0, top - b), top)
        exact = config.q * SR / freqs[octave[0]]  # its longest window
        n_fft = 2 ** int(np.ceil(np.log2(exact)))
        frames = np.lib.stride_tricks.sliding_window_view(np.pad(y, (n_fft // 2, n_fft)), n_fft)
        spectra = np.fft.rfft(frames[::hop][: out.shape[1]], axis=1)
        for k in octave:
            n = np.arange(lengths[k]) - lengths[k] // 2 + 1
            w = np.roll(get_window(config.window, int(lengths[k])), -1)
            g = np.zeros(n_fft, dtype=np.complex128)
            g[n + n_fft // 2] = w / w.sum() * np.exp(-2j * np.pi * freqs[k] * n / SR)
            out[k] = spectra @ np.fft.ifft(g)[: n_fft // 2 + 1]
    return out


@pytest.mark.parametrize("window", WINDOW_NAMES)
def test_two_habits_of_librosa_explain_the_rest_of_the_difference(window: WindowName) -> None:
    """Without downsampling, imitating both brings every window to the rounding of complex64."""
    y = np.random.default_rng(1).standard_normal(22_050)
    config = CqtConfig(window=window, hop_length=2205)
    assert _error(_like_librosa(y, config), librosa_cqt(y, SR, config)) < 1e-6


def test_librosa_refuses_the_bins_whose_band_crosses_nyquist() -> None:
    with pytest.raises(ValueError, match="Nyquist"):
        librosa_cqt(_signal(0), SR, CqtConfig(n_bins=267))


# --- Properties ---


@given(
    bins_per_octave=st.sampled_from([12, 24, 36, 48]),
    position=st.floats(0, 1),
    offset=st.floats(-0.4, 0.4),
    phase=st.floats(0, 2 * np.pi),
    name=st.sampled_from(sorted(OURS)),
)
def test_a_pure_tone_peaks_in_the_expected_bin(
    bins_per_octave: int, position: float, offset: float, phase: float, name: str
) -> None:
    last = len(cqt_frequencies(SR, CqtConfig(bins_per_octave=bins_per_octave))) - 1
    bin_ = round(position * last)
    freq = C2_HZ * 2 ** ((bin_ + offset) / bins_per_octave)
    y = sum_of_sines([freq], [1.0], sr=SR, duration=1.1, phases=[phase])
    # One frame, in the middle: the longest window (1.05 s) is then inside the clip.
    config = CqtConfig(bins_per_octave=bins_per_octave, hop_length=len(y) // 2)
    out = np.abs(OURS[name](y, SR, config))[:, 1]
    assert np.argmax(out) == bin_


@given(a=st.floats(-10, 10), b=st.floats(-10, 10), seed=st.integers(0, 2**32 - 1))
def test_linearity(a: float, b: float, seed: int) -> None:
    x1, x2 = np.random.default_rng(seed).standard_normal((2, 1500))
    config = CqtConfig(fmin=440.0, n_bins=36, hop_length=500)
    for impl in OURS.values():
        lhs = impl(a * x1 + b * x2, SR, config)
        rhs = a * impl(x1, SR, config) + b * impl(x2, SR, config)
        assert np.max(np.abs(lhs - rhs)) <= 1e-12 * max(np.max(np.abs(rhs)), 1.0)


# --- The edges of the clip and of the spectrum ---


@pytest.mark.parametrize("name", OURS)
def test_a_window_cut_by_the_edge_of_the_clip_reads_half(name: str) -> None:
    """Outside the clip there are zeros: at frame 0 half of the window sees nothing (-6 dB)."""
    config = CqtConfig()
    y = sine(cqt_frequencies(SR, config)[12], sr=SR, duration=2.0)
    e2 = np.abs(OURS[name](y, SR, config))[12]
    assert e2[0] / e2[43] == pytest.approx(0.5, abs=0.01)
    # From half a window (0.31 s) on, the window is inside the clip and the level is steady.
    inside = np.arange(len(e2)) * 512 / SR
    steady = e2[(inside > 0.32) & (inside < 1.68)]
    np.testing.assert_allclose(steady, 0.5, rtol=2e-3)


def test_close_to_nyquist_a_tone_meets_its_mirror_image() -> None:
    """The default stops where the main lobe would cross Nyquist; past it the level is unsteady.

    A real tone at f has a mirror image at sr - f. If both fall in the main lobe they add with a
    phase that turns from frame to frame.
    """

    def spread(bin_: int) -> float:
        config = CqtConfig(n_bins=267, hop_length=101)
        freq = cqt_frequencies(SR, config)[bin_]
        out = np.abs(cqt_direct(sine(freq, sr=SR, duration=0.3), SR, config))[bin_, 10:-10]
        return float((out.max() - out.min()) / out.mean())

    last_default = len(cqt_frequencies(SR, CqtConfig())) - 1
    assert spread(last_default) < 0.05
    assert spread(266) > 0.5
