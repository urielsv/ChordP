"""The Dash app. Callbacks are thin wrappers around the plain functions in this package.

Each panel lives in `debugger.panels`, one module per stage; nothing here names a figure builder.
`build_app` receives both STFT implementations; it never imports one. The composition root
(`debugger.composition`, used by `__main__`) is the only place that picks them.
"""

from collections.abc import Sequence
from typing import Any

from dash import Dash, Input, Output, Patch, State, dcc, html, no_update
from dash.exceptions import PreventUpdate

from chordp.dsp.stft import RealArray, Stft
from chordp.dsp.windows import WINDOW_NAMES
from chordp.synth.strings import NUM_STRINGS
from debugger.analysis import time_range_from_relayout, wav_data_uri
from debugger.panels import Context, Panel, collect_panels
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
    to_chord_config,
    to_query,
    to_stft_config,
)
from debugger.sync import time_range_patch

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


def build_layout(settings: Settings, panels: tuple[Panel, ...]) -> html.Div:
    """The page for `settings`. Ids in `CONTROL_IDS` hold the controls."""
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
            html.Div(controls, className="controls"),
            html.Div(id="error", className="error"),
            html.Audio(id="audio", controls=True, style={"width": "100%"}),
            *[
                html.Div(
                    [*panel.body(), html.Div(id=f"{panel.id}-error", className="error")],
                    id=f"panel-{panel.id}",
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
.error { color: #b00020; min-height: 1.2em; }
"""


def build_app(*, ours: Stft, oracle: Stft, settings: Settings | None = None) -> Dash:
    """The debugger app. `ours` and `oracle` are the two injected STFT implementations."""
    app = Dash(__name__, title="ChordP debugger")
    app.index_string = app.index_string.replace("{%css%}", "{%css%}<style>" + CSS + "</style>")
    panels = collect_panels()
    app.layout = build_layout(settings or Settings(), panels)

    @app.callback(
        *[Output(i, "value") for i in CONTROL_IDS],
        Input("url", "search"),
    )
    def controls_from_url(search: str | None) -> tuple[object, ...]:  # pyright: ignore[reportUnusedFunction]
        try:
            return values_from_settings(from_query(search))
        except ValueError:
            return values_from_settings(Settings())

    @app.callback(
        Output("chord", "value", allow_duplicate=True),
        Input("preset", "value"),
        prevent_initial_call=True,
    )
    def preset_to_chord(name: str | None) -> object:  # pyright: ignore[reportUnusedFunction]
        return format_positions(PRESETS[name]) if name in PRESETS else no_update

    @app.callback(
        Output("url", "search"),
        Output("audio", "src"),
        Output("error", "children"),
        *[Input(i, "value") for i in CONTROL_IDS],
        State("url", "search"),
        # The first render waits for `controls_from_url`, so a shared URL is not overwritten by
        # the defaults the layout starts with.
        prevent_initial_call=True,
    )
    def update(*args: object) -> tuple[object, ...]:  # pyright: ignore[reportUnusedFunction]
        *values, current = args
        try:
            s = settings_from_values(*values)
            audio = wav_data_uri(validate(s), SAMPLE_RATE)
        except ValueError as exc:
            return no_update, no_update, f"Invalid settings: {exc}"
        query = to_query(s)
        return no_update if query == current else query, audio, ""

    for panel in panels:
        _register_panel(app, panel, ours, oracle)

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

    synced = [graph_id for panel in panels for graph_id in panel.graphs_3d]

    @app.callback(
        # A list, so the callback is multi-output even with one graph and returns a list.
        [Output(graph_id, "figure", allow_duplicate=True) for graph_id in synced],
        Input("time-range", "data"),
        prevent_initial_call=True,
    )
    def sync_3d_views(time_range: list[float] | None) -> list[Patch]:  # pyright: ignore[reportUnusedFunction]
        return [time_range_patch(time_range) for _ in synced]

    return app


def _register_panel(app: Dash, panel: Panel, ours: Stft, oracle: Stft) -> None:
    """The callback that renders one panel from the controls."""

    @app.callback(
        [Output(*output) for output in panel.outputs],
        Output(f"{panel.id}-error", "children"),
        [Input(*i) for i in panel.inputs],
        [Input(i, "value") for i in CONTROL_IDS],
        State("time-range", "data"),
        prevent_initial_call=True,
    )
    def update_panel(  # pyright: ignore[reportUnusedFunction]
        inputs: list[object], values: list[object], time_range: list[float] | None
    ) -> tuple[Sequence[object], str]:
        keep = [no_update] * len(panel.outputs)
        try:
            settings = settings_from_values(*values)
            validate(settings)
        except ValueError:
            return keep, ""  # the page-level error line reports it
        try:
            context = Context(ours, oracle, tuple(inputs), time_range)
            return list(panel.render(settings, context)), ""
        except ValueError as exc:
            return keep, f"Invalid settings: {exc}"
