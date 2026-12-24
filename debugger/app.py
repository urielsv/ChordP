"""The Dash app. Callbacks are thin wrappers around the plain functions in this package.

`build_app` receives both STFT implementations; it never imports one. The composition root
(`debugger.composition`, used by `__main__`) is the only place that picks them.
"""

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import plotly.graph_objects as go
from dash import Dash, Input, Output, Patch, State, dcc, html, no_update
from dash.exceptions import PreventUpdate

from chordp.dsp.stft import RealArray, Stft
from chordp.dsp.windows import WINDOW_NAMES
from chordp.synth.chord import ChordConfig, render_chord
from chordp.synth.strings import NUM_STRINGS
from debugger.analysis import AbMetrics, helix, time_range_from_relayout, wav_data_uri
from debugger.figures import (
    HELIX_FREQ_RANGE,
    ab_figure,
    clip_figure,
    helix_figure,
    waterfall_figure,
)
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
from debugger.sync import (
    HELIX_GRAPH_ID,
    SYNCED_3D_GRAPHS,
    WATERFALL_GRAPH_ID,
    time_range_patch,
)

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
HELIX_DEFAULT_FREQ = 110.0  # Hz. A2, the lowest note of the default chord.
HELIX_STEP = 0.5  # Hz


@lru_cache(maxsize=4)
def _clip(settings: Settings) -> RealArray:
    """The rendered clip for `settings`, so a slider move does not synthesize again."""
    y, _ = render_chord(to_chord_config(settings), sr=SAMPLE_RATE, seed=settings.seed)
    return y


def render_helix(
    settings: Settings, f: float, time_range: list[float] | None = None
) -> tuple[go.Figure, str]:
    """The helix figure at `f` Hz and its readout. Raises ValueError on invalid settings.

    A new figure replaces the scene, so it starts on the shared `time_range` (if any) instead of
    the full clip.
    """
    y = _clip(settings)
    magnitude = helix(y, SAMPLE_RATE, f).magnitude
    fig = helix_figure(y, SAMPLE_RATE, f)
    if time_range is not None:
        fig.update_layout(scene_xaxis={"range": list(time_range)})
    return fig, (f"f = {f:g} Hz   |center of mass| = |X(f)| / N = {magnitude:.5f}")


@dataclass(frozen=True)
class Rendered:
    """Everything one set of settings puts on the page."""

    clip: go.Figure
    audio_src: str
    ab: go.Figure
    metrics: AbMetrics
    waterfall: go.Figure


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


def render(settings: Settings, ours: Stft, oracle: Stft) -> Rendered:
    """Synthesize the clip and build every view. Raises ValueError on invalid settings."""
    config: ChordConfig = to_chord_config(settings)
    y, _ = render_chord(config, sr=SAMPLE_RATE, seed=settings.seed)
    stft_config = to_stft_config(settings)
    ab, metrics = ab_figure(y, SAMPLE_RATE, ours, oracle, stft_config)
    return Rendered(
        clip=clip_figure(y, SAMPLE_RATE, ours, stft_config),
        audio_src=wav_data_uri(y, SAMPLE_RATE),
        ab=ab,
        metrics=metrics,
        waterfall=waterfall_figure(y, SAMPLE_RATE, ours, stft_config),
    )


def metrics_text(m: AbMetrics) -> str:
    return (
        f"max error {m.max_error:.3e}   RMS error {m.rms_error:.3e}   "
        f"correlation {m.correlation:.12f}"
    )


def _field(label: str, component: Any) -> html.Label:
    return html.Label([html.Span(label, className="label"), component], className="field")


def build_layout(settings: Settings) -> html.Div:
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
            dcc.Graph(id="clip-graph", config={"displaylogo": False}),
            html.H3("STFT A/B: ours against the oracle"),
            html.Pre(id="metrics"),
            dcc.Graph(id="ab-graph", config={"displaylogo": False}),
            html.H3("STFT waterfall (follows the time range of the views above)"),
            dcc.Graph(id=WATERFALL_GRAPH_ID, config={"displaylogo": False}),
            html.H3("Phasor helix: the clip times exp(-i 2 pi f t)"),
            dcc.Slider(
                HELIX_FREQ_RANGE[0],
                HELIX_FREQ_RANGE[1],
                HELIX_STEP,
                value=HELIX_DEFAULT_FREQ,
                id="helix-freq",
                marks={int(m): f"{int(m)} Hz" for m in (100, 200, 400, 600, 800, 1000)},
                tooltip={"placement": "bottom", "always_visible": True},
                updatemode="mouseup",
            ),
            html.Pre(id="helix-readout"),
            dcc.Graph(id=HELIX_GRAPH_ID, config={"displaylogo": False}, style={"height": "600px"}),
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
    app.layout = build_layout(settings or Settings())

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
        Output("clip-graph", "figure"),
        Output("audio", "src"),
        Output("ab-graph", "figure"),
        Output("metrics", "children"),
        Output(WATERFALL_GRAPH_ID, "figure"),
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
            rendered = render(s, ours, oracle)
        except ValueError as exc:
            return (no_update,) * 6 + (f"Invalid settings: {exc}",)
        query = to_query(s)
        return (
            no_update if query == current else query,
            rendered.clip,
            rendered.audio_src,
            rendered.ab,
            metrics_text(rendered.metrics),
            rendered.waterfall,
            "",
        )

    @app.callback(
        Output(HELIX_GRAPH_ID, "figure"),
        Output("helix-readout", "children"),
        Input("helix-freq", "value"),
        *[Input(i, "value") for i in CONTROL_IDS],
        State("time-range", "data"),
        prevent_initial_call=True,
    )
    def update_helix(f: float, *args: object) -> tuple[object, ...]:  # pyright: ignore[reportUnusedFunction]
        *values, time_range = args
        try:
            return render_helix(settings_from_values(*values), float(f), time_range)  # pyright: ignore[reportArgumentType]
        except ValueError as exc:
            return no_update, f"Invalid settings: {exc}"

    @app.callback(
        Output("time-range", "data"),
        Input("clip-graph", "relayoutData"),
    )
    def store_time_range(relayout: dict[str, object] | None) -> list[float]:  # pyright: ignore[reportUnusedFunction]
        # Only zoom, pan and reset events change the range. Ignoring the rest (the initial
        # `autosize`, for one) keeps a Patch from reaching a 3D graph before its first figure.
        if not relayout or not any(k.startswith("xaxis") for k in relayout):
            raise PreventUpdate
        return list(time_range_from_relayout(relayout, to_chord_config(Settings()).duration))

    @app.callback(
        # A list, so the callback is multi-output even with one graph and returns a list.
        [Output(graph_id, "figure", allow_duplicate=True) for graph_id in SYNCED_3D_GRAPHS],
        Input("time-range", "data"),
        prevent_initial_call=True,
    )
    def sync_3d_views(time_range: list[float] | None) -> list[Patch]:  # pyright: ignore[reportUnusedFunction]
        return [time_range_patch(time_range) for _ in SYNCED_3D_GRAPHS]

    return app
