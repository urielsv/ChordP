"""Feature flags: the registry, the URL round trip, hidden panels and new stages."""

from typing import Any

import pytest
from dash import dcc, html, no_update
from hypothesis import given
from hypothesis import strategies as st

from chordp.dsp.stft import stft
from debugger.app import build_app, controls_from_query, update_panel, values_from_settings
from debugger.composition import StageImplementations, load_registry
from debugger.flags import HIDDEN, SHOWN, Flag
from debugger.panels import Panel, Slot, collect_panels, declared_flags
from debugger.settings import Settings, from_query, to_query

REGISTRY = load_registry()
PANELS = collect_panels()
FLAGS = declared_flags(PANELS, REGISTRY)
BY_ID = {p.id: p for p in PANELS}
CONTROLS = values_from_settings(Settings())

# Written by the Phase 1 debugger: no flags.
PHASE_1_URL = (
    "?synth=karplus-strong&chord=1:3,2:2&strum=35&dir=up&detune=0,0,0,0,12,0"
    "&seed=4&nfft=1024&window=blackman&hop=100"
)


def test_the_registry_names_both_stft_implementations() -> None:
    assert list(REGISTRY["stft"].by_name) == ["ours", "librosa"]
    assert REGISTRY["stft"].by_name["ours"] is stft


def test_each_stft_view_has_a_picker_built_from_the_registry() -> None:
    flags = {f.key: f for f in FLAGS}
    for key in ("stft-clip", "stft-ab-a", "stft-ab-b", "stft-waterfall"):
        assert flags[key].choices == ("ours", "librosa")
    assert flags["stft-ab-b"].default == "librosa"
    assert flags["stft-clip"].default == flags["stft-ab-a"].default == "ours"


def test_every_panel_has_an_on_off_switch_that_starts_on() -> None:
    flags = {f.key: f for f in FLAGS}
    assert set(BY_ID) == {"clip", "ab", "waterfall", "helix"}
    for panel_id in BY_ID:
        assert flags[f"show-{panel_id}"].default == SHOWN


@given(st.fixed_dictionaries({f.key: st.sampled_from(f.choices) for f in FLAGS}))
def test_flags_round_trip_through_the_query(chosen: dict[str, str]) -> None:
    defaults = {f.key: f.default for f in FLAGS}
    flags = tuple(sorted((k, v) for k, v in chosen.items() if v != defaults[k]))
    settings = Settings(seed=3, flags=flags)
    assert from_query(to_query(settings), FLAGS) == settings


def test_flags_are_written_to_the_query() -> None:
    query = to_query(Settings(flags=(("show-ab", HIDDEN), ("stft-waterfall", "librosa"))))
    assert "show-ab=off" in query
    assert "stft-waterfall=librosa" in query


def test_a_phase_1_url_loads_with_every_flag_at_its_default() -> None:
    settings = from_query(PHASE_1_URL, FLAGS)
    assert settings.flags == ()
    assert (settings.seed, settings.n_fft, settings.hop) == (4, 1024, 100)
    assert to_query(settings) == PHASE_1_URL


def test_a_flag_at_its_default_is_dropped_and_a_bad_value_raises() -> None:
    assert from_query("?show-ab=on&stft-clip=ours", FLAGS) == Settings()
    with pytest.raises(ValueError, match="stft-clip"):
        from_query("?stft-clip=banjo", FLAGS)


def test_the_url_sets_the_flag_controls_and_a_bad_url_gives_the_defaults() -> None:
    n = len(CONTROLS)
    keys = [f.key for f in FLAGS]
    values = controls_from_query("?show-helix=off&stft-clip=librosa", FLAGS)[n:]
    shown = dict(zip(keys, values, strict=True))
    assert shown["show-helix"] == []
    assert shown["show-ab"] == [SHOWN]
    assert shown["stft-clip"] == "librosa"
    assert controls_from_query("?stft-clip=banjo", FLAGS) == controls_from_query("", FLAGS)


def _spy_registry(calls: list[str]) -> dict[str, StageImplementations]:
    def spy(name: str) -> Any:
        def run(y, sr, config):  # type: ignore[no-untyped-def]
            calls.append(name)
            return stft(y, sr, config)

        return run

    return {"stft": StageImplementations({n: spy(n) for n in ("a", "b")}, ours="a", oracle="b")}


def _update(
    panel: Panel, registry: Any, flags: dict[str, str], **kwargs: Any
) -> tuple[list[Any], str, dict[str, str]]:
    values = {f.key: f.default for f in declared_flags((panel,), registry)} | flags
    inputs = (110.0,) if panel.id == "helix" else ()
    return update_panel(panel, registry, CONTROLS, values, inputs, **kwargs)


@pytest.mark.parametrize("panel_id", list(BY_ID))
def test_a_disabled_panel_is_hidden_and_does_no_work(
    panel_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_synth(*args: object, **kwargs: object) -> None:
        raise AssertionError("a hidden panel rendered the clip")

    monkeypatch.setattr("debugger.panels.common.render_chord", no_synth)
    monkeypatch.setattr("debugger.panels.common._render_clip", no_synth)
    calls: list[str] = []
    panel = BY_ID[panel_id]
    outputs, error, style = _update(panel, _spy_registry(calls), {f"show-{panel_id}": HIDDEN})
    assert outputs == [no_update] * len(panel.outputs)
    assert (error, calls) == ("", [])
    assert style == {"display": "none"}


@pytest.mark.parametrize(
    ("panel_id", "flags", "expected"),
    [
        ("clip", {}, ["a"]),
        ("clip", {"stft-clip": "b"}, ["b"]),
        ("waterfall", {"stft-waterfall": "b"}, ["b"]),
        ("ab", {}, ["a", "b"]),
        ("ab", {"stft-ab-a": "b", "stft-ab-b": "a"}, ["b", "a"]),
    ],
)
def test_each_view_runs_the_implementation_its_flag_names(
    panel_id: str, flags: dict[str, str], expected: list[str]
) -> None:
    calls: list[str] = []
    outputs, error, style = _update(BY_ID[panel_id], _spy_registry(calls), flags)
    assert (calls, error, style) == (expected, "", {})
    assert outputs[0].data


def test_the_ab_panel_titles_name_the_chosen_implementations() -> None:
    outputs, _, _ = _update(BY_ID["ab"], REGISTRY, {"stft-ab-b": "ours"})
    titles = [a.text for a in outputs[0].layout.annotations]
    assert titles[:2] == ["ours", "ours"]
    assert "max error 0.000e+00" in outputs[1]


@pytest.mark.parametrize("panel_id", ["clip", "waterfall"])
def test_a_panel_turned_back_on_takes_the_shared_time_range(panel_id: str) -> None:
    outputs, _, _ = _update(BY_ID[panel_id], REGISTRY, {}, time_range=[0.5, 1.0], turned_on=True)
    layout = outputs[0].layout
    axis = layout.scene.xaxis if panel_id == "waterfall" else layout.xaxis
    assert list(axis.range) == [0.5, 1.0]


def test_a_panel_reports_settings_it_cannot_render() -> None:
    flags = {f.key: f.default for f in declared_flags((BY_ID["clip"],), REGISTRY)}
    bad = values_from_settings(Settings(n_fft=8192, positions=((9, 0),)))
    outputs, error, _ = update_panel(BY_ID["clip"], REGISTRY, bad, flags, ())
    assert outputs == [no_update]
    assert error == ""  # the page-level error line reports invalid settings


def test_a_new_stage_adds_pickers_and_options_by_declaring_them() -> None:
    registry = {"cqt": StageImplementations({"direct": len, "kernel": max}, "direct", "kernel")}
    panel = Panel(
        id="cqt",
        title="CQT",
        order=500,
        body=lambda: [html.Div(id="cqt-out")],
        outputs=(("cqt-out", "children"),),
        render=lambda settings, context: (
            f"{context.implementation('cqt-impl').__name__} {context.choice('cqt-bins')}",
        ),
        slots=(Slot("cqt-impl", "CQT", "cqt"),),
        options=(Flag("cqt-bins", "Bins per octave", ("12", "36"), "36"),),
    )
    flags = declared_flags((panel,), registry)
    assert [f.key for f in flags] == ["show-cqt", "cqt-impl", "cqt-bins"]
    outputs, _, _ = _update(panel, registry, {"cqt-bins": "12"})
    assert outputs == ["len 12"]


def test_two_flags_cannot_share_a_url_key() -> None:
    clash = Panel(
        id="x", title="x", order=1, body=list, outputs=(), render=lambda s, c: (),
        options=(Flag("seed", "Seed", ("1",), "1"),),
    )  # fmt: skip
    with pytest.raises(ValueError, match="seed"):
        declared_flags((clash,), REGISTRY)


def test_the_app_has_a_control_for_every_flag() -> None:
    app = build_app(REGISTRY)
    found = {c.id: c for c in app.layout._traverse() if getattr(c, "id", None)}  # pyright: ignore
    for flag in FLAGS:
        assert isinstance(found[f"flag-{flag.key}"], dcc.Checklist | dcc.Dropdown)
    for panel_id in BY_ID:
        assert f"panel-{panel_id}" in found
