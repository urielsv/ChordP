"""The HPSS panels and figures, through the public callbacks."""

import base64
import io
import wave

import numpy as np
import pytest

from debugger.app import update_panel, values_from_settings
from debugger.composition import load_registry
from debugger.flags import NumberFlag
from debugger.panels import collect_panels
from debugger.settings import Settings

REGISTRY = load_registry()
PANELS = {p.id: p for p in collect_panels()}
CONTROLS = values_from_settings(Settings())


def _render(panel_id: str, settings: Settings | None = None, **chosen: object) -> list[object]:
    """The panel's outputs and error line, with its flags at their defaults but for `chosen`."""
    panel = PANELS[panel_id]
    flags = panel.flags(REGISTRY)
    controls = {f.key: f.to_control(f.default) for f in flags}
    controls.update({key.replace("_", "-"): value for key, value in chosen.items()})
    hpss_controls = {
        f.component_id: f.default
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


def test_the_two_players_add_up_to_the_clip() -> None:
    fig, harmonic, percussive, readout, error = _render("hpss")
    assert error == ""
    assert [t.name for t in fig.data] == ["harmonic part", "percussive part"]  # pyright: ignore
    from debugger.panels.common import clip

    # Within the rounding of 16-bit audio.
    total = _samples(harmonic) + _samples(percussive)
    np.testing.assert_allclose(total, clip(Settings()), atol=2 / 32768)
    assert "0.00 % of the clip's energy" in str(readout)


def test_the_margin_flag_leaves_something_out() -> None:
    *_, readout, error = _render("hpss", hpss_margin=3.0)
    assert error == ""
    assert "0.00 %" not in str(readout)


def test_settings_that_cannot_be_inverted_are_reported() -> None:
    *_, error = _render("hpss", Settings(n_fft=1024, hop=1024))
    assert "cannot be inverted" in str(error)


@pytest.mark.parametrize("part", ["harmonic", "percussive"])
def test_the_ab_view_reports_a_rounding_difference(part: str) -> None:
    _, metrics, error = _render("hpss-ab", hpss_ab_part=part)
    assert error == ""
    spectral, audio = str(metrics).splitlines()
    assert float(spectral.split()[2]) < 1e-9
    assert float(audio.split()[-1]) < 1e-9
