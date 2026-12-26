"""The HPSS panels and figures, through the public callbacks."""

import base64
import io
import wave

import numpy as np
import pytest

from chordp.dsp.hpss import HpssConfig, hpss
from chordp.dsp.istft import istft
from chordp.dsp.stft import StftConfig, stft
from debugger.analysis import magnitude_db
from debugger.app import update_panel, values_from_settings
from debugger.composition import load_registry
from debugger.flags import NumberFlag
from debugger.panels import collect_panels
from debugger.panels.common import clip
from debugger.settings import SAMPLE_RATE, Settings

REGISTRY = load_registry()
PANELS = {p.id: p for p in collect_panels()}
CONTROLS = values_from_settings(Settings())


def _render(panel_id: str, settings: Settings | None = None, **chosen: object) -> list[object]:
    """The panel's outputs and error line, with its flags at their defaults but for `chosen`.

    The kernel, power and margin reach the A/B panel as the HPSS panel's controls.
    """
    panel = PANELS[panel_id]
    flags = panel.flags(REGISTRY)
    controls = {f.key: f.to_control(f.default) for f in flags}
    controls.update({key.replace("_", "-"): value for key, value in chosen.items()})
    hpss_controls = {
        f.component_id: chosen.get(f.key.replace("-", "_"), f.default)
        for f in PANELS["hpss"].flags(REGISTRY)
        if isinstance(f, NumberFlag)
    }
    inputs = tuple(hpss_controls[i] for i, _ in panel.inputs)
    values = CONTROLS if settings is None else values_from_settings(settings)
    outputs, error, _ = update_panel(panel, REGISTRY, values, controls, inputs)
    return [*outputs, error]


def _samples(uri: object) -> np.ndarray:
    assert isinstance(uri, str)
    with wave.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1]))) as f:
        return np.frombuffer(f.readframes(f.getnframes()), dtype="<i2") / 32768.0


def test_each_player_holds_its_own_part() -> None:
    fig, harmonic, percussive, readout, error = _render("hpss")
    assert error == ""
    assert [t.name for t in fig.data] == ["harmonic part", "percussive part"]  # pyright: ignore

    y, config = clip(Settings()), StftConfig()
    parts = hpss(stft(y, SAMPLE_RATE, config), SAMPLE_RATE, HpssConfig())
    for player, part in zip((harmonic, percussive), parts, strict=True):
        expected = istft(part, SAMPLE_RATE, config, len(y))
        # Within the rounding of 16-bit audio.
        np.testing.assert_allclose(_samples(player), expected, atol=1 / 32768)
    assert "0.00 % of the clip's energy" in str(readout)
    assert "amplifies" not in str(readout)


def test_a_hop_that_amplifies_is_announced() -> None:
    *_, readout, error = _render("hpss", Settings(hop=2000))
    assert error == ""
    assert "amplifies errors near the frame edges up to 522 times" in str(readout)


def test_the_margin_flag_leaves_something_out() -> None:
    *_, readout, error = _render("hpss", hpss_margin=3.0)
    assert error == ""
    assert "0.00 %" not in str(readout)


def test_settings_that_cannot_be_inverted_are_reported() -> None:
    *_, error = _render("hpss", Settings(n_fft=1024, hop=1024))
    assert "cannot be inverted" in str(error)


def _max_error(metrics: object) -> float:
    return float(str(metrics).split()[2])


@pytest.mark.parametrize("part", ["harmonic", "percussive"])
def test_the_ab_view_compares_ours_with_librosa(part: str) -> None:
    b = next(f for f in PANELS["hpss-ab"].flags(REGISTRY) if f.key == "hpss-ab-b")
    assert b.default == "librosa"
    _, metrics, error = _render("hpss-ab", hpss_ab_part=part)
    assert error == ""
    # Two implementations round differently; one compared with itself would give exactly 0.
    assert 0 < _max_error(metrics) < 1e-9
    assert float(str(metrics).split()[-1]) < 1e-9
    _, metrics, _ = _render("hpss-ab", hpss_ab_part=part, hpss_ab_b="ours")
    assert _max_error(metrics) == 0


@pytest.mark.parametrize(("part", "index"), [("harmonic", 0), ("percussive", 1)])
def test_the_ab_view_uses_the_settings_of_the_hpss_panel(part: str, index: int) -> None:
    fig, _, error = _render("hpss-ab", hpss_ab_part=part, hpss_margin=3.0)
    assert error == ""
    spec = stft(clip(Settings()), SAMPLE_RATE, StftConfig())
    expected = hpss(spec, SAMPLE_RATE, HpssConfig(margin=3.0))[index]
    # The panel's dB are below the peak of B's part; a shift by a constant is all that can differ.
    shown = np.asarray(fig.data[0].z)  # pyright: ignore
    difference = shown - magnitude_db(expected, ref=float(np.abs(expected).max()))[: len(shown)]
    np.testing.assert_allclose(difference, 0, atol=1e-6)
