"""Debugger views: A/B metrics, downsampling caps, the figures and the app layout."""

import numpy as np
import pytest

from chordp.dsp.stft import StftConfig, stft
from chordp.synth.signals import sine
from debugger.analysis import (
    MAX_HEATMAP_CELLS,
    MAX_WAVEFORM_POINTS,
    ab_metrics,
    downsample_heatmap,
    downsample_waveform,
    time_range_from_relayout,
    wav_data_uri,
)
from debugger.app import (
    CONTROL_IDS,
    build_app,
    settings_from_values,
    validate,
    values_from_settings,
)
from debugger.composition import load_registry
from debugger.figures import FIGURES
from debugger.figures.stft import ab_figure, clip_figure
from debugger.panels import collect_panels
from debugger.panels.stft import render_ab
from debugger.settings import Settings


def test_the_caps_are_the_documented_ones() -> None:
    assert MAX_WAVEFORM_POINTS == 50_000
    assert MAX_HEATMAP_CELLS == 200_000


def test_ab_metrics_of_identical_inputs() -> None:
    a = (np.random.default_rng(0).standard_normal((33, 5)) * (1.0 + 2.0j)).astype(np.complex128)
    m = ab_metrics(a, a)
    assert m.max_error == 0.0
    assert m.rms_error == 0.0
    assert m.correlation == pytest.approx(1.0)


def test_ab_metrics_of_a_known_scaled_difference() -> None:
    b = np.array([[3.0 + 4.0j, 0.0], [1.0, 2.0j]], dtype=np.complex128)
    a = 2.0 * b  # |a - b| = |b| = [[5, 0], [1, 2]]
    m = ab_metrics(a, b)
    assert m.max_error == pytest.approx(5.0)
    assert m.rms_error == pytest.approx(np.sqrt((25 + 0 + 1 + 4) / 4))
    assert m.correlation == pytest.approx(1.0)  # the same shape, scaled


def test_ab_metrics_anticorrelated_and_shape_mismatch() -> None:
    a = np.array([1.0, 2.0, 3.0], dtype=np.complex128)
    b = np.array([3.0, 2.0, 1.0], dtype=np.complex128)
    assert ab_metrics(a, b).correlation == pytest.approx(-1.0)
    with pytest.raises(ValueError, match="shapes"):
        ab_metrics(a, b[:2])


def test_waveform_is_capped_and_keeps_the_peaks() -> None:
    n = 400_000
    t = np.arange(n) / 22050.0
    y = np.zeros(n)
    y[123_457] = 1.0
    y[250_001] = -0.8
    xs, ys = downsample_waveform(t, y)
    assert len(xs) <= MAX_WAVEFORM_POINTS
    assert ys.max() == 1.0
    assert ys.min() == -0.8
    assert np.all(np.diff(xs) >= 0)


def test_a_short_waveform_is_left_alone() -> None:
    t = np.arange(100.0)
    xs, ys = downsample_waveform(t, t)
    assert xs is t
    assert ys is t


def test_heatmap_is_capped_keeps_the_peak_and_the_axes_match() -> None:
    x = np.linspace(0.0, 10.0, 1500)
    y = np.linspace(0.0, 11025.0, 1025)
    z = np.full((1025, 1500), -90.0)
    z[300, 700] = 0.0
    xo, yo, zo = downsample_heatmap(x, y, z)
    assert zo.size <= MAX_HEATMAP_CELLS
    assert zo.shape == (len(yo), len(xo))
    assert zo.max() == 0.0
    assert xo.min() >= 0.0
    assert xo.max() <= 10.0
    assert np.all(np.diff(xo) > 0)
    assert np.all(np.diff(yo) > 0)


def test_a_small_heatmap_is_left_alone() -> None:
    x, y, z = np.arange(4.0), np.arange(3.0), np.zeros((3, 4))
    xo, yo, zo = downsample_heatmap(x, y, z)
    assert xo is x
    assert yo is y
    assert zo is z


def test_time_range_from_relayout() -> None:
    assert time_range_from_relayout(None, 2.0) == (0.0, 2.0)
    zoom: dict[str, object] = {"xaxis2.range[0]": 0.5, "xaxis2.range[1]": 1.25}
    assert time_range_from_relayout(zoom, 2.0) == (0.5, 1.25)
    assert time_range_from_relayout({"xaxis.autorange": True}, 2.0) == (0.0, 2.0)
    assert time_range_from_relayout({"xaxis.range[0]": -1, "xaxis.range[1]": 9}, 2.0) == (0.0, 2.0)


def test_wav_data_uri_is_an_in_memory_wav() -> None:
    uri = wav_data_uri(sine(440.0, sr=8000, duration=0.1, amplitude=0.5), 8000)
    assert uri.startswith("data:audio/wav;base64,UklGR")  # "RIFF"


def test_clip_figure_shares_the_time_axis() -> None:
    y = sine(440.0, sr=22050, duration=0.5, amplitude=0.5)
    fig = clip_figure(y, 22050, stft, StftConfig(n_fft=512))
    assert [type(t).__name__ for t in fig.data] == ["Scattergl", "Heatmap"]
    assert fig.layout.xaxis.matches == "x2"


def test_ab_figure_with_the_same_implementation_twice_has_no_difference() -> None:
    y = sine(440.0, sr=22050, duration=0.5, amplitude=0.5)
    fig, metrics = ab_figure(y, 22050, stft, stft, StftConfig(n_fft=512))
    assert len(fig.data) == 3  # pyright: ignore[reportArgumentType]
    assert metrics.max_error == 0.0


def test_the_ab_panel_with_our_stft_and_librosa_agrees() -> None:
    (ab,) = (p for p in collect_panels() if p.id == "ab")
    context = ab.context(load_registry(), {"stft-ab-a": "ours", "stft-ab-b": "librosa"})
    fig, text = render_ab(Settings(n_fft=1024), context)
    assert len(fig.data) == 3
    assert "correlation 1.000000000000" in text


def test_invalid_settings_are_rejected() -> None:
    with pytest.raises(ValueError, match="string"):
        validate(Settings(positions=((9, 0),)))


def test_control_values_round_trip() -> None:
    s = Settings(synth="karplus-strong", seed=4, n_fft=512, hop=77, window="hamming")
    assert settings_from_values(*values_from_settings(s)) == s
    assert len(values_from_settings(s)) == len(CONTROL_IDS)


def test_the_app_layout_builds_with_injected_implementations() -> None:
    app = build_app(load_registry())
    assert app.layout is not None
    ids = {c.id for c in app.layout._traverse() if getattr(c, "id", None)}  # pyright: ignore
    assert set(CONTROL_IDS) <= ids
    assert {"url", "time-range", "audio", "clip-graph", "ab-graph"} <= ids


def test_the_ab_doc_figure_is_registered() -> None:
    assert FIGURES["stft-ab"].doc == "06-time-frequency-uncertainty"
    fig = FIGURES["stft-ab"].builder(0)
    assert len(fig.data) == 3  # pyright: ignore[reportArgumentType]
