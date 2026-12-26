"""The onset panel and figures: flags reach the stages, one x axis, and the doc figures."""

from dataclasses import replace
from typing import Any

from chordp.dsp.onsets import OnsetPickingConfig, OnsetStrengthConfig, pick_onsets, spectral_flux
from debugger.app import update_panel, values_from_settings
from debugger.composition import load_registry
from debugger.figures import FIGURES
from debugger.flags import NumberFlag
from debugger.panels import collect_panels
from debugger.settings import Settings

REGISTRY = load_registry()
(PANEL,) = (p for p in collect_panels() if p.id == "onsets")
DOC = "09-onset-detection"


def _render(
    settings: Settings | None = None, flags: dict[str, Any] | None = None
) -> tuple[Any, str]:
    """The panel's figure and readout, with the flags at their defaults but those in `flags`."""
    settings = settings or Settings()
    controls = {f.key: f.to_control(f.default) for f in PANEL.flags(REGISTRY)} | (flags or {})
    outputs, error, _ = update_panel(PANEL, REGISTRY, values_from_settings(settings), controls, ())
    assert error == ""
    fig, readout = outputs
    return fig, readout


def test_both_onset_stages_are_in_the_registry() -> None:
    assert REGISTRY["onset_strength"].by_name["ours"] is spectral_flux
    assert REGISTRY["onset_picking"].by_name["ours"] is pick_onsets
    assert list(REGISTRY["onset_strength"].by_name) == ["ours", "librosa"]
    assert list(REGISTRY["onset_picking"].by_name) == ["ours", "librosa"]


def test_the_option_flags_start_at_the_core_defaults() -> None:
    numbers = {f.key: f.default for f in PANEL.flags(REGISTRY) if isinstance(f, NumberFlag)}
    strength, picking = OnsetStrengthConfig(), OnsetPickingConfig()
    assert numbers == {
        "onset-lag": strength.lag,
        "onset-range-db": strength.range_db,
        "onset-delta": picking.delta,
        "onset-pre-max-ms": 1000 * picking.pre_max_s,
        "onset-post-max-ms": 1000 * picking.post_max_s,
        "onset-pre-avg-ms": 1000 * picking.pre_avg_s,
        "onset-post-avg-ms": 1000 * picking.post_avg_s,
        "onset-wait-ms": 1000 * picking.wait_s,
    }


def test_the_default_chord_is_one_onset_with_the_curve_and_the_truth() -> None:
    fig, readout = _render()
    names = {trace.name for trace in fig.data}
    assert {"waveform", "onset strength", "threshold", "detected onsets"} <= names
    assert readout.startswith("1 onset at 0.023 s")
    assert "first note at 0.000 s" in readout
    # The truth is drawn as lines over both rows: the strum and each string.
    kinds = [shape.name for shape in fig.layout.shapes]
    assert kinds.count("true strum onset") == 1
    assert kinds.count("note onset") == len(Settings().positions)


def test_the_figure_has_one_time_axis_so_the_sync_can_move_it() -> None:
    fig, _ = _render()
    layout = fig.to_dict()["layout"]
    assert "xaxis" in layout
    assert not [key for key in layout if key.startswith("xaxis") and key != "xaxis"]
    assert {trace.xaxis for trace in fig.data} <= {None, "x"}


def test_the_threshold_flag_reaches_the_picker() -> None:
    _, readout = _render(flags={"onset-delta": 1.0})
    assert readout.startswith("0 onsets")


def test_the_picker_flag_runs_librosa() -> None:
    _, ours = _render()
    _, theirs = _render(flags={"onset-picking": "librosa", "onset-strength": "librosa"})
    assert ours == theirs


def test_short_frames_split_a_slow_strum_into_its_strings() -> None:
    # 60 ms between strings, twice the picker's 30 ms windows: only the frame merges them.
    slow = replace(Settings(), strum_ms=60.0)
    _, merged = _render(replace(slow, n_fft=4096))
    _, split = _render(replace(slow, n_fft=512))
    assert merged.startswith("1 onset")
    assert split.startswith(f"{len(slow.positions)} onsets")


def test_the_doc_figures_are_registered() -> None:
    names = ("onset-detection", "strum-merging", "flux-frame-time")
    assert all(FIGURES[name].doc == DOC for name in names)


def test_strum_merging_finds_fewer_onsets_with_longer_frames() -> None:
    fig = FIGURES["strum-merging"].builder(0)
    counts = [int(a.text.split(": ")[1].split(" ")[0]) for a in fig.layout.annotations]
    assert counts == sorted(counts, reverse=True)
    assert counts[0] == 6
    assert counts[-1] == 1


def test_the_doc_figures_depend_on_the_seed() -> None:
    build = FIGURES["onset-detection"].builder
    assert build(1).to_dict() == build(1).to_dict()
    assert build(1).to_dict() != build(2).to_dict()
