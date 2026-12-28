"""The CQT's panels: which implementation runs, the caps on points, the axes and the sync."""

from typing import Any

import numpy as np
import plotly.graph_objects as go
import pytest

from chordp.dsp.cqt import CqtConfig, cqt_kernel
from chordp.synth.signals import sine
from debugger.analysis import MAX_HEATMAP_CELLS, MAX_WATERFALL_CELLS
from debugger.app import sync_patches, update_panel, values_from_settings
from debugger.composition import load_registry
from debugger.figures import FIGURES
from debugger.figures.cqt import CQT_WATERFALL_MAX_HZ, cqt_figure
from debugger.panels import collect_panels
from debugger.panels.cqt import BINS_CHOICES, CQT_WATERFALL_GRAPH_ID, MIN_HOP, to_cqt_config
from debugger.settings import Settings

REGISTRY = load_registry()
BY_ID = {p.id: p for p in collect_panels()}


def _render(
    panel_id: str, flags: dict[str, Any] | None = None, settings: Settings | None = None, **kw: Any
) -> tuple[list[Any], str]:
    panel = BY_ID[panel_id]
    controls = {f.key: f.to_control(f.default) for f in panel.flags(REGISTRY)} | (flags or {})
    values = values_from_settings(settings or Settings())
    outputs, error, _ = update_panel(panel, REGISTRY, values, controls, (), **kw)
    return outputs, error


def test_the_registry_has_the_fast_cqt_as_ours_and_librosa_as_the_oracle() -> None:
    stage = REGISTRY["cqt"]
    assert list(stage.by_name) == ["kernel", "direct", "librosa"]
    assert (stage.ours, stage.oracle) == ("kernel", "librosa")


def test_the_config_takes_the_hop_and_the_window_of_the_page() -> None:
    assert to_cqt_config(Settings(n_fft=8192), "36") == CqtConfig()  # n_fft is not the CQT's
    config = to_cqt_config(Settings(hop=128, window="blackman"), "24")
    assert config == CqtConfig(bins_per_octave=24, hop_length=128, window="blackman")


@pytest.mark.parametrize("bins", BINS_CHOICES)
def test_the_spectrogram_has_a_row_per_bin(bins: str) -> None:
    (fig,), error = _render("cqt", {"cqt-bins": bins})
    assert error == ""
    heatmap = next(t for t in fig.data if isinstance(t, go.Heatmap))
    f = np.asarray(heatmap.y)
    assert f[int(bins)] / f[0] == pytest.approx(2.0)
    assert np.asarray(heatmap.z).shape == (len(f), 87)


def test_the_frequency_axis_is_logarithmic_with_note_names() -> None:
    (fig,), _ = _render("cqt")
    axis = fig.layout.yaxis
    assert axis.type == "log"
    ticks = dict(zip(axis.ticktext, axis.tickvals, strict=True))
    assert ticks["A4"] == pytest.approx(440.0)
    assert ticks["E2"] == pytest.approx(82.41, abs=0.01)


def test_the_edge_lines_mark_half_a_window() -> None:
    """Between the lines the windows are inside the clip. At low E they start 0.31 s in."""
    y = sine(440.0, sr=22_050, duration=2.0)
    fig = cqt_figure(y, 22_050, cqt_kernel, CqtConfig())
    left, right = (t for t in fig.data if isinstance(t, go.Scatter))
    x, f = np.asarray(left.x), np.asarray(left.y)
    assert x[np.argmin(np.abs(f - 82.41))] == pytest.approx(0.312, abs=1e-3)
    np.testing.assert_allclose(np.asarray(right.x), 2.0 - x)


@pytest.mark.parametrize("bins", BINS_CHOICES)
@pytest.mark.parametrize("hop", [None, MIN_HOP])
def test_every_view_is_under_its_cap(bins: str, hop: int | None) -> None:
    settings = Settings(hop=hop)
    (fig,), _ = _render("cqt", {"cqt-bins": bins}, settings)
    (ab, _), _ = _render("cqt-ab", {"cqt-ab-bins": bins, "cqt-ab-b": "kernel"}, settings)
    (surface,), _ = _render("cqt-waterfall", {"cqt-waterfall-bins": bins}, settings)
    for trace in (*fig.data, *ab.data):
        if isinstance(trace, go.Heatmap):
            assert 0 < np.asarray(trace.z).size <= MAX_HEATMAP_CELLS
    assert 0 < np.asarray(surface.data[0].z).size <= MAX_WATERFALL_CELLS


@pytest.mark.parametrize("bins", BINS_CHOICES)
def test_the_default_waterfall_keeps_every_bin(bins: str) -> None:
    """The band is cut so that no pair of bins is merged: thirds of a semitone stay apart."""
    (fig,), _ = _render("cqt-waterfall", {"cqt-waterfall-bins": bins})
    f = np.asarray(fig.data[0].y)
    assert f[1] / f[0] == pytest.approx(2 ** (1 / int(bins)))
    assert f[-1] <= CQT_WATERFALL_MAX_HZ


def test_a_hop_that_would_make_too_many_frames_is_reported() -> None:
    for panel_id in ("cqt", "cqt-ab", "cqt-waterfall"):
        _, error = _render(panel_id, settings=Settings(hop=MIN_HOP - 1))
        assert f"hop of at least {MIN_HOP}" in error


def test_the_ab_view_compares_the_fast_cqt_with_librosa() -> None:
    (fig, text), _ = _render("cqt-ab")
    assert [t.name for t in fig.data][:2] == ["kernel", "librosa"]
    assert float(text.split("correlation")[1]) > 0.9999
    assert all(fig.layout[a].type == "log" for a in ("yaxis", "yaxis2", "yaxis3"))


def test_the_waterfall_follows_the_time_range() -> None:
    panel = BY_ID["cqt-waterfall"]
    assert panel.graphs_3d == (CQT_WATERFALL_GRAPH_ID,)
    (fig,), _ = _render("cqt-waterfall", time_range=[0.5, 1.0])
    assert list(fig.layout.scene.xaxis.range) == [0.5, 1.0]
    assert "time" in fig.layout.scene.xaxis.title.text
    assert len(sync_patches([0.5, 1.0], [["on"]])) == 1


@pytest.mark.parametrize("name", ["cqt-ab", "cqt-waterfall", "cqt-vs-stft", "cqt-kernels"])
def test_the_doc_figures_are_registered(name: str) -> None:
    assert FIGURES[name].doc == "08-constant-q-transform"
