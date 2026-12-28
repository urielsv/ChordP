"""Onset detection: the strength and picking stages, the time of a frame, the whole detector."""

import librosa
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from chordp.dsp.onsets import (
    OnsetPicking,
    OnsetPickingConfig,
    OnsetStrength,
    OnsetStrengthConfig,
    PickingWindows,
    adaptive_threshold,
    detect_onsets,
    flux_times,
    normalize,
    pick_onsets,
    spectral_flux,
    usable_frames,
)
from chordp.dsp.stft import StftConfig, stft
from chordp.synth.chord import ChordConfig, render_chord
from chordp.synth.progression import ProgressionConfig, Strum, render_progression
from chordp.synth.signals import sine
from reference.librosa_onsets import librosa_onset_strength, librosa_pick_onsets

SR = 22_050

# Every implementation of the OnsetStrength Protocol. Adding one here adds its contract tests.
STRENGTHS: dict[str, OnsetStrength] = {"ours": spectral_flux, "librosa": librosa_onset_strength}
PICKERS: dict[str, OnsetPicking] = {"ours": pick_onsets, "librosa": librosa_pick_onsets}


def _magnitude(seed: int, bins: int = 65, frames: int = 40) -> np.ndarray:
    """A seeded non-negative spectrogram with some silent cells, as an STFT magnitude would have."""
    rng = np.random.default_rng(seed)
    magnitude = rng.exponential(1.0, (bins, frames)) * 10.0 ** rng.uniform(-6, 1, (1, frames))
    magnitude[rng.random((bins, frames)) < 0.05] = 0.0
    return magnitude


def test_flux_worked_by_hand() -> None:
    # Peak 100 is 40 dB, so the floor is -40 dB and the frame before the clip sits on it.
    # dB: [[0, 20, 20], [0, 0, 40]]. Rises, rectified: [[40, 20, 0], [40, 0, 40]].
    magnitude = np.array([[1.0, 10.0, 10.0], [1.0, 1.0, 100.0]])
    flux = spectral_flux(magnitude, OnsetStrengthConfig(range_db=80.0))
    np.testing.assert_allclose(flux, [40.0, 10.0, 20.0])


@pytest.mark.parametrize("name", STRENGTHS)
@pytest.mark.parametrize("lag", [1, 2, 5])
def test_contract_one_value_per_frame(name: str, lag: int) -> None:
    magnitude = _magnitude(0)
    out = STRENGTHS[name](magnitude, OnsetStrengthConfig(lag=lag))
    assert out.shape == (magnitude.shape[1],)
    assert out.dtype == np.float64
    assert np.all(out >= 0.0)


# A/B tolerance: max |ours - oracle| over the curve, in dB. Both add the same float64 numbers in
# another order, so they differ by rounding only: at most 7e-15 dB measured, on values up to 40 dB.
AB_ATOL_DB = 1e-9


@pytest.mark.parametrize("lag", [1, 2, 3])
@pytest.mark.parametrize("range_db", [40.0, 80.0, 120.0])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_ab_against_librosa_on_random_spectrograms(seed: int, lag: int, range_db: float) -> None:
    magnitude = _magnitude(seed)
    config = OnsetStrengthConfig(lag=lag, range_db=range_db)
    ours = spectral_flux(magnitude, config)
    theirs = librosa_onset_strength(magnitude, config)
    assert np.max(np.abs(ours - theirs)) < AB_ATOL_DB


@pytest.mark.parametrize("n_fft", [512, 2048])
def test_ab_against_librosa_on_a_strummed_chord(n_fft: int) -> None:
    y, _ = render_chord(ChordConfig(((1, 3), (2, 2), (3, 0), (4, 1), (5, 0))), sr=SR, seed=0)
    magnitude = np.abs(stft(y, SR, StftConfig(n_fft=n_fft)))
    config = OnsetStrengthConfig()
    ours = spectral_flux(magnitude, config)
    assert np.max(np.abs(ours - librosa_onset_strength(magnitude, config))) < AB_ATOL_DB


@pytest.mark.parametrize("name", STRENGTHS)
def test_silence_has_no_flux(name: str) -> None:
    assert np.all(STRENGTHS[name](np.zeros((33, 20)), OnsetStrengthConfig()) == 0.0)


@pytest.mark.parametrize("name", STRENGTHS)
def test_a_constant_spectrogram_rises_only_against_the_silence_before_the_clip(name: str) -> None:
    magnitude = np.tile(_magnitude(3, frames=1), (1, 12))
    out = STRENGTHS[name](magnitude, OnsetStrengthConfig(lag=2))
    assert np.all(out[:2] > 0.0)
    np.testing.assert_array_equal(out[2:], 0.0)


def test_a_fall_gives_no_flux() -> None:
    magnitude = np.array([[100.0, 1.0, 1.0], [50.0, 5.0, 0.0]])
    np.testing.assert_array_equal(spectral_flux(magnitude, OnsetStrengthConfig())[1:], 0.0)


def test_lag_compares_with_the_frame_lag_hops_back() -> None:
    magnitude = np.array([[1.0, 1.0, 10.0, 10.0, 100.0]])  # dB: 0, 0, 20, 20, 40; floor -40
    np.testing.assert_allclose(
        spectral_flux(magnitude, OnsetStrengthConfig(lag=2)), [40.0, 40.0, 20.0, 20.0, 20.0]
    )


def test_default_strength_config() -> None:
    assert OnsetStrengthConfig() == OnsetStrengthConfig(lag=1, range_db=80.0)
    with pytest.raises(AttributeError):
        OnsetStrengthConfig().lag = 2  # pyright: ignore[reportAttributeAccessIssue]


@pytest.mark.parametrize(
    "kwargs", [{"lag": 0}, {"range_db": 0.0}, {"range_db": -3.0}, {"range_db": float("inf")}]
)
def test_invalid_strength_config_raises(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError, match=r"lag|range_db"):
        OnsetStrengthConfig(**kwargs)  # pyright: ignore[reportArgumentType]


def test_invalid_magnitude_raises() -> None:
    with pytest.raises(ValueError, match="2-D"):
        spectral_flux(np.zeros(10), OnsetStrengthConfig())
    with pytest.raises(ValueError, match="non-negative"):
        spectral_flux(-np.ones((3, 3)), OnsetStrengthConfig())


# --- Onset picking ---
# At 10 frames per second these seconds are whole frames: max over n-1..n+1, mean over n-2..n+2.
FRAME_RATE = 10.0
SMALL = OnsetPickingConfig(
    pre_max_s=0.1, post_max_s=0.1, pre_avg_s=0.2, post_avg_s=0.2, delta=0.1, wait_s=0.1
)


def test_windows_in_frames() -> None:
    assert SMALL.windows(FRAME_RATE) == PickingWindows(1, 1, 2, 2, 1)
    # The defaults at 22 050 Hz and hop 512 (43.07 frames per second), to the nearest frame.
    assert OnsetPickingConfig().windows(SR / 512) == PickingWindows(1, 0, 4, 4, 1)


def test_picking_worked_by_hand() -> None:
    envelope = np.array([0.0, 1.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.5, 0.0])
    # Scaled to [0, 1]: 1/3 at frame 1, 1 at frame 4, 1/6 at frame 7. At frame 7 the mean of
    # frames 5 to 8 is 1/24, so the threshold is 1/24 + 0.1 = 0.142 and 1/6 is above it.
    np.testing.assert_allclose(normalize(envelope)[[1, 4, 7]], [1 / 3, 1.0, 1 / 6])
    threshold = adaptive_threshold(normalize(envelope), SMALL.windows(FRAME_RATE), SMALL.delta)
    assert threshold[7] == pytest.approx(1 / 24 + 0.1)
    for name, pick in PICKERS.items():
        assert list(pick(envelope, FRAME_RATE, SMALL)) == [1, 4, 7], name
        higher = OnsetPickingConfig(**{**SMALL.__dict__, "delta": 0.15})
        assert list(pick(envelope, FRAME_RATE, higher)) == [1, 4], name


@pytest.mark.parametrize("name", PICKERS)
def test_wait_skips_a_second_peak_too_close(name: str) -> None:
    envelope = np.array([0.0, 2.0, 0.0, 1.9, 0.0, 0.0, 0.0, 0.0])
    narrow = OnsetPickingConfig(**{**SMALL.__dict__, "pre_max_s": 0.0, "post_max_s": 0.0})
    assert list(PICKERS[name](envelope, FRAME_RATE, narrow)) == [1, 3]
    waiting = OnsetPickingConfig(**{**narrow.__dict__, "wait_s": 0.2})
    assert list(PICKERS[name](envelope, FRAME_RATE, waiting)) == [1]


@pytest.mark.parametrize("name", PICKERS)
@pytest.mark.parametrize("envelope", [np.zeros(30), np.full(30, 4.0), np.zeros(0)])
def test_a_flat_curve_has_no_onsets(name: str, envelope: np.ndarray) -> None:
    picked = PICKERS[name](envelope, FRAME_RATE, OnsetPickingConfig())
    assert picked.dtype == np.int64
    assert len(picked) == 0


@pytest.mark.parametrize("seed", range(20))
def test_ab_picking_against_librosa(seed: int) -> None:
    rng = np.random.default_rng(seed)
    envelope = rng.exponential(1.0, 300)
    config = OnsetPickingConfig(
        pre_max_s=float(rng.uniform(0, 0.1)),
        post_max_s=float(rng.uniform(0, 0.1)),
        pre_avg_s=float(rng.uniform(0.05, 0.3)),
        post_avg_s=float(rng.uniform(0.05, 0.3)),
        delta=float(rng.uniform(0, 0.3)),
        wait_s=float(rng.uniform(0, 0.1)),
    )
    ours = pick_onsets(envelope, SR / 512, config)
    np.testing.assert_array_equal(ours, librosa_pick_onsets(envelope, SR / 512, config))
    assert len(ours) > 0


def test_default_picking_config() -> None:
    assert OnsetPickingConfig() == OnsetPickingConfig(
        pre_max_s=0.03, post_max_s=0.0, pre_avg_s=0.1, post_avg_s=0.1, delta=0.07, wait_s=0.03
    )


@pytest.mark.parametrize(
    "kwargs",
    [{"pre_max_s": -0.01}, {"post_avg_s": float("nan")}, {"delta": -0.1}, {"wait_s": -1.0}],
)
def test_invalid_picking_config_raises(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError, match=r"_s|delta"):
        OnsetPickingConfig(**kwargs)


# --- The time of a frame ---


def test_a_flux_value_gets_the_time_of_the_first_sample_its_frame_adds() -> None:
    # With center=True frame m spans samples m*hop - n_fft/2 to m*hop + n_fft/2. Frame m - 1
    # ends at (m - 1)*hop + n_fft/2, so the samples new to frame m start there.
    config = StftConfig(n_fft=2048, hop_length=512)
    np.testing.assert_allclose(flux_times(4, SR, config, lag=1), np.array([0, 2, 3, 4]) * 512 / SR)
    # Without centering, frame m starts at m*hop: frame m - 1 ends at (m - 1)*hop + n_fft.
    uncentered = StftConfig(n_fft=1000, hop_length=100, center=False)
    np.testing.assert_allclose(flux_times(2, SR, uncentered, lag=1), np.array([0, 1000]) / SR)


def test_the_frames_compared_with_silence_get_time_zero() -> None:
    """They are compared with the silence before the clip, which holds no samples, so anything
    in them can be new: the earliest it can have started is the first sample of the clip."""
    config = StftConfig(n_fft=2048, hop_length=512)
    np.testing.assert_allclose(
        flux_times(5, SR, config, lag=3), np.array([0, 0, 0, 4, 5]) * 512 / SR
    )


def test_with_a_longer_lag_the_time_is_still_the_first_sample_new_since_the_previous_frame() -> (
    None
):
    """A rise shows from the first frame that holds the onset, and the picker takes that one, so
    the time does not move back by the lag."""
    config = StftConfig(n_fft=2048, hop_length=512)
    for lag in (2, 4):
        np.testing.assert_allclose(
            flux_times(8, SR, config, lag=lag)[lag:], flux_times(8, SR, config, lag=1)[lag:]
        )


@pytest.mark.parametrize(("n_fft", "lag"), [(2048, 1), (2048, 2), (1024, 1)])
def test_librosa_gives_a_flux_value_the_time_of_the_last_sample_its_frame_adds(
    n_fft: int, lag: int
) -> None:
    """librosa's `center=True` shifts the curve by n_fft // (2 hop) frames and calls frame k
    k*hop/sr: the right edge of the frame, one hop after our time whatever the lag."""
    hop = n_fft // 4
    y, _ = render_chord(ChordConfig(((1, 0), (2, 2))), sr=SR, seed=1)
    config = StftConfig(n_fft=n_fft, hop_length=hop)
    magnitude = np.abs(stft(y, SR, config))
    db = librosa.power_to_db(magnitude**2, ref=1.0, amin=1e-10, top_db=80.0)
    shifted = librosa.onset.onset_strength(
        S=db, lag=lag, max_size=1, center=True, n_fft=n_fft, hop_length=hop
    )
    shift = n_fft // (2 * hop)
    ours = spectral_flux(magnitude, OnsetStrengthConfig(lag=lag))
    # Past librosa's zeros at the start, its frame k holds our frame k - shift.
    np.testing.assert_allclose(shifted[lag + shift :], ours[lag : len(ours) - shift], atol=1e-9)
    times = flux_times(len(ours), SR, config, lag=lag)
    theirs = librosa.frames_to_time(np.arange(len(ours)) + shift, sr=SR, hop_length=hop)
    # Past the frames compared with silence, whose time is 0 for us.
    np.testing.assert_allclose((theirs - times)[lag:], hop / SR)


def _detect(y: np.ndarray, stft_config: StftConfig = StftConfig(), **kwargs: object):  # noqa: B008
    return detect_onsets(
        y,
        SR,
        stft=stft,
        stft_config=stft_config,
        strength=spectral_flux,
        picking=pick_onsets,
        **kwargs,  # pyright: ignore[reportArgumentType]
    )


def _burst(onset_s: float, freq: float, duration_s: float = 1.5) -> np.ndarray:
    """Silence, then a decaying tone from `onset_s` on."""
    n = np.arange(round(duration_s * SR))
    start = round(onset_s * SR)
    tail = np.exp(-3.0 * (n[start:] - start) / SR)
    y = np.zeros(len(n))
    y[start:] = tail * np.sin(2 * np.pi * freq * (n[start:] - start) / SR)
    return y


@settings(max_examples=40, deadline=None)
@given(
    onset_s=st.floats(0.2, 0.8),
    freq=st.floats(80.0, 2000.0),
    n_fft=st.sampled_from([512, 1024, 2048, 4096]),
)
def test_a_tone_from_silence_is_found_within_one_hop_of_its_start(
    onset_s: float, freq: float, n_fft: int
) -> None:
    """The stated time is right to a hop at hop = n_fft / 4. It is not unbiased: see chapter 09
    for the mean error of tones, clicks and strums."""
    config = StftConfig(n_fft=n_fft)
    found = _detect(_burst(onset_s, freq), config).times
    assert len(found) == 1
    assert abs(found[0] - round(onset_s * SR) / SR) <= config.hop / SR


def test_silence_gives_no_onset() -> None:
    assert len(_detect(np.zeros(SR)).times) == 0


@settings(max_examples=30, deadline=None)
@given(
    freq=st.floats(60.0, 4000.0),
    amplitude=st.floats(1e-3, 1.0),
    noise=st.sampled_from([0.0, 1e-3, 1e-2]),
    n_fft=st.sampled_from([512, 2048, 4096]),
    phase=st.floats(0.0, 2 * np.pi),
    seed=st.integers(0, 2**32 - 1),
)
def test_a_steady_tone_gives_no_onset_after_the_start(
    freq: float, amplitude: float, noise: float, n_fft: int, phase: float, seed: int
) -> None:
    """The tone sounds to the last sample, so the clip ends with a cut, which is no onset."""
    y = amplitude * sine(freq, sr=SR, duration=2.0, phase=phase)
    y = y + noise * amplitude * np.random.default_rng(seed).standard_normal(len(y))
    found = _detect(y, StftConfig(n_fft=n_fft)).times
    assert np.all(found <= StftConfig(n_fft=n_fft).hop / SR)


def test_the_frames_past_the_end_of_the_clip_are_not_picked() -> None:
    config = StftConfig(n_fft=2048, hop_length=512)
    # 4096 samples: frame m ends at m*512 + 1024, inside the clip up to m = 6.
    assert usable_frames(4096, config) == 7
    assert usable_frames(4095, config) == 6
    assert usable_frames(100, StftConfig(n_fft=2048, center=False)) == 0
    detection = _detect(sine(440.0, sr=SR, duration=1.0), config)
    assert detection.usable == usable_frames(SR, config) < len(detection.envelope)
    # The cut at the end is the largest rise of the curve, past the frames the picker sees.
    assert int(np.argmax(detection.envelope[1:])) + 1 >= detection.usable


def test_one_onset_per_strum_of_a_progression() -> None:
    chord = ChordConfig(((1, 3), (2, 2), (3, 0), (4, 1), (5, 0)), duration=0.8)
    up = ChordConfig(((0, 3), (1, 2), (2, 0), (3, 0), (4, 0), (5, 3)), direction="up", duration=0.8)
    config = ProgressionConfig(tuple(Strum(0.8 * i, (chord, up)[i % 2]) for i in range(4)))
    y, truth = render_progression(config, sr=SR, seed=0)
    found = _detect(y).times
    assert len(found) == len(truth)
    np.testing.assert_allclose(found, [s.onset_s for s in truth], atol=0.05)


@pytest.mark.parametrize("lag", [1, 2, 3, 4])
@pytest.mark.parametrize("n_fft", [1024, 2048, 4096])
def test_a_strum_at_the_start_of_the_clip_is_found_at_time_zero(lag: int, n_fft: int) -> None:
    y, _ = render_chord(ChordConfig(((1, 3), (2, 2), (3, 0), (4, 1), (5, 0))), sr=SR, seed=0)
    found = _detect(y, StftConfig(n_fft=n_fft), strength_config=OnsetStrengthConfig(lag=lag)).times
    assert list(found) == [0.0]  # one strum, one onset: the frames compared with silence share 0


def test_two_picks_at_the_same_time_are_one_onset() -> None:
    """With a long lag the picker can take two of the frames compared with silence, which share
    time 0; they are one onset, the earliest frame."""
    y, _ = render_chord(ChordConfig(((1, 3), (2, 2), (3, 0), (4, 1), (5, 0))), sr=SR, seed=0)
    detection = _detect(y, strength_config=OnsetStrengthConfig(lag=4))
    assert list(detection.times) == [0.0]
    assert list(detection.frames) == [0]


@settings(max_examples=30, deadline=None)
@given(onset_s=st.floats(0.2, 0.8), freq=st.floats(80.0, 2000.0), lag=st.integers(2, 4))
def test_a_longer_lag_finds_a_tone_within_one_hop_too(
    onset_s: float, freq: float, lag: int
) -> None:
    config = StftConfig()
    found = _detect(
        _burst(onset_s, freq), config, strength_config=OnsetStrengthConfig(lag=lag)
    ).times
    assert abs(found[0] - round(onset_s * SR) / SR) <= config.hop / SR
