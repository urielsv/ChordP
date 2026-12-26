"""Feature flags: the registry, the URL round trip, hidden panels and new stages."""

from types import SimpleNamespace
from typing import Any

import plotly.graph_objects as go
import pytest
from dash import dcc, html, no_update
from hypothesis import given
from hypothesis import strategies as st

from chordp.dsp.stft import stft
from debugger.app import (
    build_app,
    build_layout,
    controls_from_query,
    update_panel,
    values_from_settings,
)
from debugger.composition import StageImplementations, load_registry
from debugger.discovery import submodules
from debugger.figures import collect_figures
from debugger.figures.common import FigureSpec
from debugger.flags import (
    HIDDEN,
    SHOWN,
    AnyFlag,
    Flag,
    NumberFlag,
    Value,
    flag_values,
    non_default,
)
from debugger.panels import Panel, Slot, collect_panels, declared_flags
from debugger.settings import SETTING_KEYS, Settings, from_query, rejected_flags, to_query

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
        flag = flags[key]
        assert isinstance(flag, Flag)
        assert flag.choices == ("ours", "librosa")
    assert flags["stft-ab-b"].default == "librosa"
    assert flags["stft-clip"].default == flags["stft-ab-a"].default == "ours"


def test_every_panel_has_an_on_off_switch_that_starts_on() -> None:
    flags = {f.key: f for f in FLAGS}
    assert {"clip", "ab", "waterfall", "helix"} <= set(BY_ID)  # later stages add more
    for panel_id in BY_ID:
        assert flags[f"show-{panel_id}"].default == SHOWN


# Numeric flags of no real stage, so that the tests do not depend on which stages use them.
THRESHOLD = NumberFlag("t-threshold", "Threshold", 0.0, 1.0, 0.05, 0.3)
KERNEL = NumberFlag("t-kernel", "Kernel size", 1, 31, 2, 17, integer=True)
TOLERANCE = NumberFlag("t-tolerance", "Tolerance", 1.0, 100.0, 1.0, None)
GAIN = NumberFlag("t-gain", "Gain", -12.0, 12.0, 0.5, 0.0, slider=True)
NUMBERS = (THRESHOLD, KERNEL, TOLERANCE, GAIN)


def _values_of(flag: AnyFlag) -> st.SearchStrategy[Value]:
    if isinstance(flag, Flag):
        return st.sampled_from(flag.choices)
    if flag.integer:
        steps = range(int(flag.minimum), int(flag.maximum) + 1, int(flag.step))
        numbers: st.SearchStrategy[Value] = st.sampled_from(steps)
    else:
        numbers = st.floats(flag.minimum, flag.maximum)
    return numbers | st.none() if flag.default is None else numbers


ALL_FLAGS = (*FLAGS, *NUMBERS)


@given(st.fixed_dictionaries({f.key: _values_of(f) for f in ALL_FLAGS}))
def test_flags_round_trip_through_the_query(chosen: dict[str, Value]) -> None:
    settings = Settings(seed=3, flags=non_default(ALL_FLAGS, chosen))
    loaded = from_query(to_query(settings), ALL_FLAGS)
    assert loaded == settings
    assert flag_values(ALL_FLAGS, loaded.flags) == chosen


def test_flags_are_written_to_the_query() -> None:
    query = to_query(Settings(flags=(("show-ab", HIDDEN), ("stft-waterfall", "librosa"))))
    assert "show-ab=off" in query
    assert "stft-waterfall=librosa" in query


def test_a_phase_1_url_loads_with_every_flag_at_its_default() -> None:
    settings = from_query(PHASE_1_URL, FLAGS)
    assert settings.flags == ()
    assert (settings.seed, settings.n_fft, settings.hop) == (4, 1024, 100)
    assert to_query(settings) == PHASE_1_URL


def test_a_flag_at_its_default_is_dropped() -> None:
    assert from_query("?show-ab=on&stft-clip=ours", FLAGS) == Settings()


def test_an_invalid_flag_takes_its_default_and_the_rest_of_the_url_survives() -> None:
    query = "?stft-clip=banjo&seed=4&nfft=1024&show-helix=off"
    settings = from_query(query, FLAGS)
    assert (settings.seed, settings.n_fft) == (4, 1024)
    assert settings.flags == (("show-helix", HIDDEN),)
    (message,) = rejected_flags(query, FLAGS)
    assert "stft-clip" in message
    assert "banjo" in message
    notice = controls_from_query(query, FLAGS)[-1]
    assert isinstance(notice, str)
    assert "banjo" in notice
    assert controls_from_query(PHASE_1_URL, FLAGS)[-1] == ""


def test_an_invalid_setting_still_gives_all_the_defaults() -> None:
    assert controls_from_query("?synth=banjo&show-helix=off", FLAGS) == controls_from_query(
        "", FLAGS
    )


def test_the_setting_keys_are_those_the_query_writes() -> None:
    written = to_query(Settings(hop=1)).lstrip("?").split("&")
    assert {pair.split("=")[0] for pair in written} == SETTING_KEYS


@pytest.mark.parametrize(
    ("flag", "text"),
    [
        (THRESHOLD, "1.5"),
        (THRESHOLD, "-0.1"),
        (THRESHOLD, "nan"),
        (THRESHOLD, "inf"),
        (THRESHOLD, "high"),
        (KERNEL, "2.5"),
        (KERNEL, "4"),  # between steps: only odd sizes
        (KERNEL, "33"),
    ],
)
def test_a_number_flag_rejects_what_is_out_of_range_or_not_a_number(
    flag: NumberFlag, text: str
) -> None:
    with pytest.raises(ValueError, match=flag.key):
        flag.parse(text)
    with pytest.raises(ValueError, match=flag.key):
        flag.from_control(text)
    assert from_query(f"?{flag.key}={text}", (flag,)) == Settings()


def test_a_cleared_number_box_means_the_default() -> None:
    assert THRESHOLD.from_control(None) == 0.3
    assert KERNEL.from_control("") == 17
    assert TOLERANCE.from_control(None) is None
    assert TOLERANCE.to_control(None) is None


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"minimum": 1.0, "maximum": 1.0}, "minimum < maximum"),
        ({"step": 0.0}, "step"),
        ({"integer": True, "default": 1}, "whole minimum and step"),
        ({"maximum": float("inf")}, "finite"),
        ({"default": 2.0}, "must be from"),
        ({"default": None, "slider": True}, "slider"),
    ],
)
def test_a_badly_declared_number_flag_fails_at_once(kwargs: dict[str, Any], message: str) -> None:
    good: dict[str, Any] = {"minimum": 0.0, "maximum": 1.0, "step": 0.1, "default": 0.5}
    with pytest.raises(ValueError, match=message):
        NumberFlag("t", "T", **(good | kwargs))


def _number_panel(seen: list[tuple[object, ...]]) -> Panel:
    def render(settings: Settings, context: Any) -> tuple[Any, ...]:
        seen.append(
            (
                context.number("t-threshold"),
                context.integer("t-kernel"),
                context.number("t-tolerance"),
                context.number("t-gain"),
            )
        )
        return ("done",)

    return Panel(
        id="numbers",
        title="numbers",
        order=900,
        body=lambda: [html.Div(id="numbers-out")],
        outputs=(("numbers-out", "children"),),
        render=render,
        options=NUMBERS,
    )


def test_number_flags_reach_the_panel_typed() -> None:
    seen: list[tuple[object, ...]] = []
    panel = _number_panel(seen)
    _update(panel, REGISTRY, {})
    _update(panel, REGISTRY, {"t-threshold": 1, "t-kernel": 5.0, "t-tolerance": 50, "t-gain": -3})
    assert seen == [(0.3, 17, None, 0.0), (1.0, 5, 50.0, -3.0)]
    assert [type(v) for v in seen[1]] == [float, int, float, float]


def test_a_number_out_of_range_is_reported_and_nothing_is_rendered() -> None:
    seen: list[tuple[object, ...]] = []
    outputs, error, _ = _update(_number_panel(seen), REGISTRY, {"t-threshold": 7})
    assert outputs == [no_update]
    assert "t-threshold" in error
    assert seen == []


def test_number_flags_are_inputs_and_sliders() -> None:
    panel = _number_panel([])
    page = build_layout(Settings(flags=(("t-kernel", "5"),)), (panel,), REGISTRY)
    found: dict[str, Any] = {c.id: c for c in page._traverse() if getattr(c, "id", None)}  # pyright: ignore
    kernel, tolerance = found["flag-t-kernel"], found["flag-t-tolerance"]
    assert (kernel.type, kernel.value, kernel.min, kernel.max, kernel.step) == (
        "number",
        5,
        1,
        31,
        2,
    )
    assert tolerance.value is None
    assert isinstance(found["flag-t-gain"], dcc.Slider)


def test_a_panel_switched_off_in_the_url_starts_hidden() -> None:
    page = build_layout(Settings(flags=(("show-helix", HIDDEN),)), PANELS, REGISTRY)
    found: dict[str, Any] = {c.id: c for c in page._traverse() if getattr(c, "id", None)}  # pyright: ignore
    assert found["panel-helix"].style == {"display": "none"}
    assert found["panel-clip"].style == {}


def test_the_url_sets_the_flag_controls() -> None:
    n = len(CONTROLS)
    keys = [f.key for f in FLAGS]
    values = controls_from_query("?show-helix=off&stft-clip=librosa", FLAGS)[n:-1]
    shown = dict(zip(keys, values, strict=True))
    assert shown["show-helix"] == []
    assert shown["show-ab"] == [SHOWN]
    assert shown["stft-clip"] == "librosa"


def _spy_registry(calls: list[str]) -> dict[str, StageImplementations]:
    """The real registry, every implementation recording "stage:name" when it runs."""

    def spy(label: str, real: Any) -> Any:
        def run(*args: object, **kwargs: object) -> object:
            calls.append(label)
            return real(*args, **kwargs)

        return run

    return {
        stage: StageImplementations(
            {name: spy(f"{stage}:{name}", f) for name, f in entry.by_name.items()},
            entry.ours,
            entry.oracle,
        )
        for stage, entry in REGISTRY.items()
    }


def _update(
    panel: Panel, registry: Any, controls: dict[str, Any], **kwargs: Any
) -> tuple[list[Any], str, dict[str, str]]:
    """The panel's callback with every control at its default but those in `controls`."""
    defaults = {f.key: f.to_control(f.default) for f in panel.flags(registry)}
    inputs = (110.0,) if panel.id == "helix" else (None,) * len(panel.inputs)
    return update_panel(panel, registry, CONTROLS, defaults | controls, inputs, **kwargs)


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
    outputs, error, style = _update(panel, _spy_registry(calls), {f"show-{panel_id}": []})
    assert outputs == [no_update] * len(panel.outputs)
    assert (error, calls) == ("", [])
    assert style == {"display": "none"}


@pytest.mark.parametrize(
    ("panel_id", "flags", "expected"),
    [
        ("clip", {}, ["stft:ours"]),
        ("clip", {"stft-clip": "librosa"}, ["stft:librosa"]),
        ("waterfall", {"stft-waterfall": "librosa"}, ["stft:librosa"]),
        ("ab", {}, ["stft:ours", "stft:librosa"]),
        (
            "ab",
            {"stft-ab-a": "librosa", "stft-ab-b": "ours"},
            ["stft:librosa", "stft:ours"],
        ),
        ("cqt", {}, ["cqt:kernel"]),
        ("cqt", {"cqt-impl": "direct"}, ["cqt:direct"]),
        ("cqt-ab", {}, ["cqt:kernel", "cqt:librosa"]),
        ("cqt-waterfall", {"cqt-waterfall-impl": "librosa"}, ["cqt:librosa"]),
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


def test_a_panel_leaves_invalid_settings_to_the_page_error_line() -> None:
    controls = {f.key: f.to_control(f.default) for f in BY_ID["clip"].flags(REGISTRY)}
    bad = values_from_settings(Settings(n_fft=8192, positions=((9, 0),)))
    outputs, error, _ = update_panel(BY_ID["clip"], REGISTRY, bad, controls, ())
    assert outputs == [no_update]
    assert error == ""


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


def _panel(panel_id: str, **kwargs: Any) -> Panel:
    return Panel(
        id=panel_id,
        title=panel_id,
        order=1,
        body=list,
        outputs=(),
        render=lambda s, c: (),
        **kwargs,
    )


def test_a_stage_may_have_no_oracle() -> None:
    registry = {"notes": StageImplementations({"ours": len}, ours="ours")}
    (_, picker) = declared_flags((_panel("n", slots=(Slot("n-impl", "N", "notes"),)),), registry)
    assert isinstance(picker, Flag)
    assert (picker.choices, picker.default) == (("ours",), "ours")
    wants_oracle = _panel("n", slots=(Slot("n-impl", "N", "notes", oracle=True),))
    with pytest.raises(ValueError, match="has none"):
        declared_flags((wants_oracle,), registry)


def test_a_slot_of_an_unknown_stage_says_what_to_add() -> None:
    panel = _panel("x", slots=(Slot("x-impl", "X", "vocoder"),))
    with pytest.raises(ValueError, match=r"composition/vocoder\.py"):
        declared_flags((panel,), REGISTRY)


@pytest.mark.parametrize(
    ("package", "export"),
    [
        ("debugger.composition", "STAGE"),
        ("debugger.figures", "FIGURES"),
        ("debugger.panels", "PANELS"),
    ],
)
def test_every_stage_module_defines_its_export(package: str, export: str) -> None:
    modules = [m for m in submodules(package) if not m.__name__.endswith(".common")]
    assert modules
    for module in modules:  # a misspelt export would make the stage vanish without a word
        assert hasattr(module, export), f"{module.__name__} has no {export}"


def test_two_panels_cannot_share_an_id(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = SimpleNamespace(PANELS=(_panel("x"), _panel("x")))
    monkeypatch.setattr("debugger.panels.submodules", lambda package: [fake])
    with pytest.raises(ValueError, match="share an id"):
        collect_panels()


def test_two_figures_cannot_share_a_name(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = SimpleNamespace(FIGURES={"twice": FigureSpec(lambda seed: go.Figure(), "doc")})
    monkeypatch.setattr("debugger.figures.submodules", lambda package: [fake, fake])
    with pytest.raises(ValueError, match="twice"):
        collect_figures()


def test_two_flags_cannot_share_a_url_key() -> None:
    clash = _panel("x", options=(Flag("seed", "Seed", ("1",), "1"),))
    with pytest.raises(ValueError, match="seed"):
        declared_flags((clash,), REGISTRY)


def test_the_app_has_a_control_for_every_flag() -> None:
    app = build_app(REGISTRY)
    found = {c.id for c in app.layout._traverse() if getattr(c, "id", None)}  # pyright: ignore
    assert {f.component_id for f in FLAGS} <= found
    assert {f"panel-{panel_id}" for panel_id in BY_ID} <= found
