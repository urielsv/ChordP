"""The Dash app. Callbacks are thin wrappers around the plain functions in this package.

Each panel lives in `debugger.panels`, one module per stage; nothing here names a figure builder.
`build_app` receives the registry of implementations; it never imports one. The composition root
(`debugger.composition`, loaded by `__main__`) is the only place that names them.
"""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from itertools import islice
from pathlib import Path
from typing import Any

from dash import Dash, Input, Output, State, ctx, dcc, html, no_update
from dash.exceptions import PreventUpdate
from flask import Flask, request

from chordp.dsp.stft import RealArray
from chordp.dsp.windows import WINDOW_NAMES
from chordp.synth.strings import NUM_STRINGS
from debugger.analysis import time_range_from_relayout, wav_data_uri
from debugger.composition import Registry
from debugger.feedback import INBOX
from debugger.feedback_box import feedback_box, register_feedback
from debugger.flags import (
    HIDDEN,
    SHOWN,
    AnyFlag,
    NumberFlag,
    Value,
    flag_values,
    non_default,
    switch_key,
)
from debugger.panels import Panel, collect_panels, declared_flags
from debugger.panels.common import clip
from debugger.panels.stft import CLIP_GRAPH_ID
from debugger.settings import (
    DIRECTIONS,
    N_FFT_CHOICES,
    PRESETS,
    SAMPLE_RATE,
    SYNTHS,
    Settings,
    format_positions,
    from_controls,
    from_query,
    rejected_flags,
    to_chord_config,
    to_query,
    to_stft_config,
)
from debugger.sync import PLOT_X, SCENE_X, time_range_patch

DOCS_URL = "http://127.0.0.1:8000"  # where the docs site is served
LOCAL_NAMES = ("127.0.0.1", "localhost")
MAX_REQUEST_BYTES = 1 << 20  # the largest real request, a full note, is under 0.1 MiB

STRING_NAMES = ("E2", "A2", "D3", "G3", "B3", "E4")  # lowest string first

# Control ids in the order the callbacks pass their values.
DETUNE_IDS = tuple(f"detune-{i}" for i in range(NUM_STRINGS))
CONTROL_IDS = (
    "synth",
    "chord",
    "strum",
    "direction",
    *DETUNE_IDS,
    "seed",
    "n-fft",
    "hop",
    "window",
)
N_BEFORE_DETUNE = 4


def settings_from_values(*values: Any) -> Settings:
    """The positional values of `CONTROL_IDS` to settings (the callback's plain core)."""
    synth, chord, strum, direction = values[:N_BEFORE_DETUNE]
    detune = tuple(values[N_BEFORE_DETUNE : N_BEFORE_DETUNE + NUM_STRINGS])
    seed, n_fft, hop, window = values[N_BEFORE_DETUNE + NUM_STRINGS :]
    return from_controls(synth, chord, strum, direction, detune, seed, n_fft, hop, window)


def values_from_settings(s: Settings) -> tuple[Any, ...]:
    """Settings to the positional control values, the inverse of `settings_from_values`."""
    return (
        s.synth,
        format_positions(s.positions),
        s.strum_ms,
        s.direction,
        *s.detune_cents,
        s.seed,
        s.n_fft,
        s.hop,
        s.window,
    )


def validate(settings: Settings) -> RealArray:
    """The clip of `settings`. Raises ValueError if no panel could render them."""
    to_stft_config(settings)
    return clip(settings)


def _field(label: str, component: Any) -> html.Label:
    return html.Label([html.Span(label, className="label"), component], className="field")


def _flag_control(flag: AnyFlag, value: Value) -> Any:
    if isinstance(flag, NumberFlag):
        return _field(f"{flag.label} ({flag.hint})", _number_control(flag, value))
    if flag.is_switch:
        return dcc.Checklist(
            [{"label": flag.label, "value": SHOWN}],
            [SHOWN] if value == SHOWN else [],
            id=flag.component_id,
        )
    control = dcc.Dropdown(list(flag.choices), str(value), id=flag.component_id, clearable=False)
    return _field(flag.label, control)


def _number_control(flag: NumberFlag, value: Value) -> Any:
    if flag.slider:
        assert isinstance(value, int | float)
        return dcc.Slider(
            flag.minimum,
            flag.maximum,
            flag.step,
            value=value,
            id=flag.component_id,
            marks=None,
            tooltip={"placement": "bottom", "always_visible": True},
            updatemode="mouseup",
        )
    return dcc.Input(
        id=flag.component_id,
        type="number",
        min=flag.minimum,
        max=flag.maximum,
        # The browser does not send a value these attributes reject; CSS marks the box red.
        step=flag.step if flag.integer else "any",
        value=value,  # pyright: ignore[reportArgumentType]
        placeholder="automatic" if flag.default is None else None,
        debounce=True,
    )


def controls_from_query(search: str | None, flags: tuple[AnyFlag, ...]) -> tuple[object, ...]:
    """The values of `CONTROL_IDS`, then of the flag controls, then the notice.

    An invalid setting gives all the defaults. An invalid flag gives that flag's default and is
    named in the notice.
    """
    try:
        settings = from_query(search, flags)
        rejected = rejected_flags(search, flags)
    except ValueError:
        settings, rejected = Settings(), []
    values = flag_values(flags, settings.flags)
    notice = f"Ignored in the URL: {'; '.join(rejected)}" if rejected else ""
    return (
        *values_from_settings(settings),
        *[f.to_control(values[f.key]) for f in flags],
        notice,
    )


def url_from_controls(
    controls: Sequence[object], current: str | None, flags: tuple[AnyFlag, ...]
) -> tuple[object, str]:
    """The query to put in the URL and the error line, from the values of every control.

    `controls` are those of `CONTROL_IDS`, then those of `flags`. The query is `no_update` when
    the URL already holds it, or when a setting is invalid and the URL keeps the last valid one.
    """
    try:
        s = settings_from_values(*controls[: len(CONTROL_IDS)])
        validate(s)
        by_key = {
            f.key: f.from_control(v)
            for f, v in zip(flags, controls[len(CONTROL_IDS) :], strict=True)
        }
    except ValueError as exc:
        return no_update, f"Invalid settings: {exc}"
    query = to_query(replace(s, flags=non_default(flags, by_key)))
    return no_update if query == current else query, ""


def _style(shown: bool) -> dict[str, str]:
    return {} if shown else {"display": "none"}


def update_panel(
    panel: Panel,
    registry: Registry,
    values: Sequence[object],
    controls: Mapping[str, object],
    inputs: tuple[object, ...],
    time_range: list[float] | None = None,
    turned_on: bool = False,
) -> tuple[list[Any], str, dict[str, str]]:
    """A panel's callback: its outputs, its error line and the style of its section.

    `values` are those of `CONTROL_IDS` and `controls` those of the panel's flags, by flag key.
    A panel that is switched off returns before anything is synthesized or computed.
    """
    keep = [no_update] * len(panel.outputs)
    flags = panel.flags(registry)
    if flags[0].from_control(controls[switch_key(panel.id)]) == HIDDEN:
        return keep, "", _style(False)
    try:
        settings = settings_from_values(*values)
        validate(settings)
    except ValueError:
        return keep, "", _style(True)  # the page-level error line reports it
    try:
        choices = {f.key: f.from_control(controls[f.key]) for f in flags}
        context = panel.context(registry, choices, inputs, time_range, turned_on)
        return list(panel.render(settings, context)), "", _style(True)
    except ValueError as exc:
        return keep, f"Invalid settings: {exc}", _style(True)


def build_layout(
    settings: Settings, panels: tuple[Panel, ...], registry: Registry, docs_url: str = DOCS_URL
) -> html.Div:
    """The page for `settings`. Ids in `CONTROL_IDS` hold the controls."""
    chosen = flag_values(declared_flags(panels, registry), settings.flags)
    values: dict[str, Any] = dict(zip(CONTROL_IDS, values_from_settings(settings), strict=True))
    controls = [
        _field("Synth", dcc.Dropdown(list(SYNTHS), values["synth"], id="synth", clearable=False)),
        _field(
            "Preset",
            dcc.Dropdown(list(PRESETS), None, id="preset", placeholder="pick a chord"),
        ),
        _field(
            "Chord (string:fret, string 0 = low E)",
            dcc.Input(id="chord", type="text", value=values["chord"], debounce=True),
        ),
        _field(
            "Strum delay (ms)",
            dcc.Input(id="strum", type="number", min=0, value=values["strum"], debounce=True),
        ),
        _field(
            "Direction",
            dcc.RadioItems(list(DIRECTIONS), values["direction"], id="direction", inline=True),
        ),
        *[
            _field(
                f"Detune {name} (cents)",
                dcc.Input(id=i, type="number", value=values[i], debounce=True),
            )
            for i, name in zip(DETUNE_IDS, STRING_NAMES, strict=True)
        ],
        _field("Seed", dcc.Input(id="seed", type="number", step=1, value=values["seed"])),
        _field(
            "n_fft",
            dcc.Dropdown(list(N_FFT_CHOICES), values["n-fft"], id="n-fft", clearable=False),
        ),
        _field(
            "Hop (blank = n_fft / 4)",
            dcc.Input(id="hop", type="number", min=1, step=1, value=values["hop"], debounce=True),
        ),
        _field(
            "Window",
            dcc.Dropdown(list(WINDOW_NAMES), values["window"], id="window", clearable=False),
        ),
    ]
    return html.Div(
        [
            dcc.Location(id="url", refresh=False),
            # Seam for the 3D views (#30, #31): the visible time range as [start_s, stop_s].
            dcc.Store(id="time-range"),
            html.H2("ChordP debugger"),
            html.A("Learning docs", id="docs-link", href=docs_url, target="_blank"),
            feedback_box(panels),
            html.Div(controls, className="controls"),
            html.H3("Feature flags"),
            html.Div(
                [
                    html.Div(
                        [_flag_control(f, chosen[f.key]) for f in panel.flags(registry)],
                        className="flags",
                    )
                    for panel in panels
                ],
                className="controls",
            ),
            html.Div(id="error", className="error"),
            html.Div(id="notice", className="error"),  # what was ignored in the URL
            html.Audio(id="audio", controls=True, style={"width": "100%"}),
            *[
                html.Div(
                    [*panel.body(), html.Div(id=f"{panel.id}-error", className="error")],
                    id=f"panel-{panel.id}",
                    style=_style(chosen[switch_key(panel.id)] == SHOWN),
                )
                for panel in panels
            ],
        ],
        className="page",
    )


CSS = """
.page { font-family: system-ui, sans-serif; max-width: 1200px; margin: 0 auto; padding: 8px 16px; }
.controls { display: grid; gap: 8px 16px;
  grid-template-columns: repeat(auto-fill, minmax(190px, 1fr)); }
.field { display: flex; flex-direction: column; font-size: 13px; }
.label { color: #555; margin-bottom: 2px; }
.field input[type=text], .field input[type=number] { padding: 6px; }
.flags { display: flex; flex-direction: column; gap: 4px; font-size: 13px; }
.field input:invalid { outline: 2px solid #b00020; }
.error { color: #b00020; min-height: 1.2em; }
"""


def _only_this_machine(server: Flask) -> None:
    """Refuse requests under another host name, and oversized ones.

    Listening on 127.0.0.1 does not stop a web page whose domain name is rebound to 127.0.0.1:
    the browser then treats the debugger as that page's own server. Such a request still carries
    the page's name in `Host`.
    """
    # For a body that does not declare its length; `check` answers the others.
    server.config["MAX_CONTENT_LENGTH"] = MAX_REQUEST_BYTES

    @server.before_request
    def check() -> tuple[str, int] | None:  # pyright: ignore[reportUnusedFunction]
        # Return the refusal: with dev tools on, Dash turns a raised one (`abort`) into a 500.
        port = request.environ["SERVER_PORT"]
        allowed = [f"{name}:{port}" for name in LOCAL_NAMES]
        if port == "80":  # browsers leave the default port out
            allowed += LOCAL_NAMES
        if request.host not in allowed:
            return "Forbidden", 403
        if (request.content_length or 0) > MAX_REQUEST_BYTES:
            return "Request too large", 413
        return None


def build_app(
    registry: Registry,
    settings: Settings | None = None,
    docs_url: str = DOCS_URL,
    inbox: Path = INBOX,
) -> Dash:
    """The debugger app. `registry` holds the injected implementations of each stage.

    `docs_url` is where the page links to the docs; feedback notes are appended to `inbox`.
    """
    app = Dash(__name__, title="ChordP debugger")
    app.index_string = app.index_string.replace("{%css%}", "{%css%}<style>" + CSS + "</style>")
    _only_this_machine(app.server)
    panels = collect_panels()
    flags = declared_flags(panels, registry)
    flag_ids = [f.component_id for f in flags]
    app.layout = build_layout(settings or Settings(), panels, registry, docs_url)
    register_feedback(app, inbox, panels)

    @app.callback(
        Output("chord", "value", allow_duplicate=True),
        Input("preset", "value"),
        prevent_initial_call=True,
    )
    def preset_to_chord(name: str | None) -> object:  # pyright: ignore[reportUnusedFunction]
        return format_positions(PRESETS[name]) if name in PRESETS else no_update

    # One callback for both directions: two would form a cycle, which Dash rejects. Its own
    # outputs do not trigger it again, so writing the URL or the controls does not come back.
    @app.callback(
        Output("url", "search"),
        Output("error", "children"),
        Output("notice", "children"),
        *[Output(i, "value") for i in (*CONTROL_IDS, *flag_ids)],
        Input("url", "search"),
        *[Input(i, "value") for i in (*CONTROL_IDS, *flag_ids)],
    )
    def sync_url(search: str | None, *controls: object) -> tuple[object, ...]:  # pyright: ignore[reportUnusedFunction]
        triggers = ctx.triggered_prop_ids.values()
        if triggers and "url" not in triggers:  # the user changed a control
            query, error = url_from_controls(controls, search, flags)
            return query, error, no_update, *[no_update] * len(controls)
        # The first call, or a URL loaded or navigated to. Until the browser has given the URL,
        # nothing is written, so the defaults of the layout do not replace a shared one.
        if search is None:
            raise PreventUpdate
        *loaded, notice = controls_from_query(search, flags)
        query, error = url_from_controls(loaded, search, flags)  # drops what was rejected
        return query, error, notice, *loaded

    @app.callback(
        Output("audio", "src"),
        *[Input(i, "value") for i in CONTROL_IDS],
        prevent_initial_call=True,
    )
    def update_audio(*values: object) -> object:  # pyright: ignore[reportUnusedFunction]
        try:
            return wav_data_uri(validate(settings_from_values(*values)), SAMPLE_RATE)
        except ValueError:
            return no_update  # `sync_url` reports it

    for panel in panels:
        _register_panel(app, panel, registry)

    @app.callback(
        Output("time-range", "data"),
        Input(CLIP_GRAPH_ID, "relayoutData"),
    )
    def store_time_range(relayout: dict[str, object] | None) -> list[float]:  # pyright: ignore[reportUnusedFunction]
        # Only zoom, pan and reset events change the range. Ignoring the rest (the initial
        # `autosize`, for one) keeps a Patch from reaching a 3D graph before its first figure.
        if not relayout or not any(k.startswith("xaxis") for k in relayout):
            raise PreventUpdate
        return list(time_range_from_relayout(relayout, to_chord_config(Settings()).duration))

    synced = [(graph_id, panel, SCENE_X) for panel in panels for graph_id in panel.graphs_3d]
    synced += [(graph_id, panel, PLOT_X) for panel in panels for graph_id in panel.graphs_2d]
    switches = [panel.flags(registry)[0] for _, panel, _ in synced]
    axes = [axis for _, _, axis in synced]

    @app.callback(
        # A list, so the callback is multi-output even with one graph and returns a list.
        [Output(graph_id, "figure", allow_duplicate=True) for graph_id, _, _ in synced],
        Input("time-range", "data"),
        [State(switch.component_id, "value") for switch in switches],
        prevent_initial_call=True,
    )
    def sync_views(time_range: list[float] | None, *shown: object) -> list[Any]:  # pyright: ignore[reportUnusedFunction]
        return sync_patches(time_range, shown, axes)

    return app


def sync_patches(
    time_range: list[float] | None,
    switches: Sequence[object],
    axes: Sequence[Sequence[str]] | None = None,
) -> list[Any]:
    """One time-range patch per synced graph, on its time axis (the 3D scene's by default);
    nothing for the graphs of panels switched off."""
    axes = axes or [SCENE_X] * len(switches)
    return [
        time_range_patch(time_range, axis) if on else no_update
        for on, axis in zip(switches, axes, strict=True)
    ]


def _register_panel(app: Dash, panel: Panel, registry: Registry) -> None:
    """The callback that renders one panel from the controls and its flags."""
    flags = panel.flags(registry)
    switch_id = flags[0].component_id

    @app.callback(
        [Output(*output) for output in panel.outputs],
        Output(f"{panel.id}-error", "children"),
        Output(f"panel-{panel.id}", "style"),
        [Input(*i) for i in panel.inputs],
        [Input(i, "value") for i in CONTROL_IDS],
        [Input(f.component_id, "value") for f in flags],
        State("time-range", "data"),
        prevent_initial_call=True,
    )
    def render_panel(*args: Any) -> tuple[Any, ...]:  # pyright: ignore[reportUnusedFunction]
        # Dash passes one positional argument per dependency, in the order declared above.
        it = iter(args)
        inputs = tuple(islice(it, len(panel.inputs)))
        values = list(islice(it, len(CONTROL_IDS)))
        controls = {f.key: next(it) for f in flags}
        time_range: list[float] | None = next(it)
        turned_on = set(ctx.triggered_prop_ids.values()) == {switch_id}
        outputs, error, style = update_panel(
            panel, registry, values, controls, inputs, time_range, turned_on
        )
        return (*outputs, error, style)
