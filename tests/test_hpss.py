"""HPSS stage: the Protocol contract, what goes where, and the A/B test against the oracle."""

import warnings

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from chordp.dsp.hpss import Hpss, HpssConfig, hpss
from chordp.dsp.istft import istft
from chordp.dsp.stft import StftConfig, stft
from chordp.synth.chord import ChordConfig, render_chord
from chordp.synth.signals import sum_of_sines
from reference.librosa_hpss import librosa_hpss

SR = 22_050
IMPLEMENTATIONS: dict[str, Hpss] = {"ours": hpss, "librosa": librosa_hpss}
ORACLES: dict[str, Hpss] = {"librosa": librosa_hpss}

# A/B tolerance: max |ours - oracle| / max |spec|. Median filter and masks are the same
# arithmetic in float64, so only rounding differs (measured below 1e-15).
AB_RTOL = 1e-12


def _chord_spec(config: StftConfig | None = None) -> np.ndarray:
    y, _ = render_chord(ChordConfig(positions=((1, 3), (2, 2), (3, 0))), sr=SR, seed=0)
    return stft(y, SR, config or StftConfig())


@pytest.mark.parametrize("name", IMPLEMENTATIONS)
def test_contract_shapes(name: str) -> None:
    spec = _chord_spec()
    parts = IMPLEMENTATIONS[name](spec, SR, HpssConfig())
    assert parts.harmonic.shape == parts.percussive.shape == spec.shape
    assert parts.harmonic.dtype == parts.percussive.dtype == np.complex128


@pytest.mark.parametrize("name", IMPLEMENTATIONS)
def test_a_steady_tone_is_harmonic_and_a_click_is_percussive(name: str) -> None:
    config = StftConfig(n_fft=1024)
    tone = sum_of_sines([440.0], [0.5], sr=SR, duration=2.0)
    click = np.zeros_like(tone)
    click[SR] = 1.0
    for y, part in ((tone, "harmonic"), (click, "percussive")):
        spec = stft(y, SR, config)
        # Away from the clip edges, where a steady tone starts and stops like a click.
        inner = slice(20, spec.shape[1] - 20)
        parts = IMPLEMENTATIONS[name](spec, SR, HpssConfig())
        kept = np.sum(np.abs(getattr(parts, part)[:, inner]) ** 2)
        assert kept > 0.999 * np.sum(np.abs(spec[:, inner]) ** 2)


@given(
    seed=st.integers(0, 2**32 - 1),
    kernel_harmonic=st.sampled_from([1, 3, 17, 101]),
    kernel_percussive=st.sampled_from([1, 5, 31]),
    power=st.floats(0.5, 8.0),
)
def test_with_margin_1_the_parts_add_up_in_spectrogram_and_audio(
    seed: int, kernel_harmonic: int, kernel_percussive: int, power: float
) -> None:
    y = np.random.default_rng(seed).standard_normal(1500)
    stft_config = StftConfig(n_fft=128)
    spec = stft(y, SR, stft_config)
    config = HpssConfig(kernel_harmonic, kernel_percussive, power=power)
    parts = hpss(spec, SR, config)
    np.testing.assert_allclose(parts.harmonic + parts.percussive, spec, atol=1e-12)
    audio = sum(istft(p, SR, stft_config, len(y)) for p in (parts.harmonic, parts.percussive))
    np.testing.assert_allclose(audio, y, atol=1e-12)


def _isolated_cell() -> np.ndarray:
    """One value alone: both medians around it are 0, so neither part has a claim."""
    spec = np.zeros((9, 9), dtype=np.complex128)
    spec[4, 4] = 1 + 1j
    return spec


@pytest.mark.parametrize(("margin", "share"), [(1.0, 0.5), (2.0, 0.0)])
@pytest.mark.parametrize("name", IMPLEMENTATIONS)
def test_a_cell_that_neither_median_sees(name: str, margin: float, share: float) -> None:
    spec = _isolated_cell()
    parts = IMPLEMENTATIONS[name](spec, SR, HpssConfig(3, 3, margin=margin))
    np.testing.assert_array_equal(parts.harmonic, share * spec)
    np.testing.assert_array_equal(parts.percussive, share * spec)


def test_a_larger_margin_leaves_a_residual() -> None:
    spec = _chord_spec()
    parts = hpss(spec, SR, HpssConfig(margin=3.0))
    residual = spec - parts.harmonic - parts.percussive
    assert np.sum(np.abs(residual) ** 2) > 0.001 * np.sum(np.abs(spec) ** 2)
    # What is left is never negative: each cell keeps at most what it had.
    assert np.all(np.abs(residual) <= np.abs(spec) * (1 + 1e-12))


@pytest.mark.parametrize("name", IMPLEMENTATIONS)
@pytest.mark.parametrize("margin", [1.0, 2.0])
def test_silence_gives_silence_without_warnings(name: str, margin: float) -> None:
    spec = np.zeros((65, 20), dtype=np.complex128)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        parts = IMPLEMENTATIONS[name](spec, SR, HpssConfig(margin=margin))
    np.testing.assert_array_equal(parts.harmonic, spec)
    np.testing.assert_array_equal(parts.percussive, spec)


@pytest.mark.parametrize("oracle", ORACLES)
@pytest.mark.parametrize(
    "config",
    [
        HpssConfig(),
        HpssConfig(31, 31),
        HpssConfig(5, 51),
        HpssConfig(power=1.0),
        HpssConfig(power=3.5),
        HpssConfig(margin=1.5),
        HpssConfig(margin=4.0, power=1.0),
    ],
    ids=str,
)
@pytest.mark.parametrize("n_fft", [512, 2048])
def test_ab_against_oracle(oracle: str, config: HpssConfig, n_fft: int) -> None:
    spec = _chord_spec(StftConfig(n_fft=n_fft))
    ours = hpss(spec, SR, config)
    theirs = ORACLES[oracle](spec, SR, config)
    for a, b in ((ours.harmonic, theirs.harmonic), (ours.percussive, theirs.percussive)):
        assert np.max(np.abs(a - b)) <= AB_RTOL * np.max(np.abs(spec))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"kernel_harmonic": 4},
        {"kernel_percussive": 0},
        {"power": 0.0},
        {"power": float("inf")},
        {"margin": 0.5},
        {"margin": float("nan")},
    ],
)
def test_invalid_config_raises(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError, match=r"kernel|power|margin"):
        HpssConfig(**kwargs)  # pyright: ignore[reportArgumentType]


def test_invalid_input_raises() -> None:
    with pytest.raises(ValueError, match="sr"):
        hpss(np.zeros((3, 3), dtype=np.complex128), 0, HpssConfig())
    with pytest.raises(ValueError, match="2-D"):
        hpss(np.zeros(3, dtype=np.complex128), SR, HpssConfig())
