"""The onset stages' panel: the onset strength, the threshold, the onsets found and the truth."""

from typing import Any

from dash import dcc, html

from chordp.dsp.onsets import OnsetPickingConfig, OnsetStrengthConfig, detect_onsets
from chordp.synth.chord import plan_notes
from debugger.figures.onsets import onset_figure, readout
from debugger.flags import NumberFlag
from debugger.panels.common import Context, Panel, Slot, clip
from debugger.settings import SAMPLE_RATE, Settings, to_chord_config, to_stft_config

ONSETS_GRAPH_ID = "onsets-graph"
READOUT_ID = "onsets-readout"

_STRENGTH, _PICKING = OnsetStrengthConfig(), OnsetPickingConfig()


def _ms(key: str, label: str, seconds: float, maximum: float) -> NumberFlag:
    return NumberFlag(key, label, 0.0, maximum, 1.0, 1000 * seconds)


OPTIONS = (
    NumberFlag("onset-lag", "Flux lag (frames)", 1, 8, 1, _STRENGTH.lag, integer=True),
    NumberFlag(
        "onset-range-db", "Log floor (dB below the peak)", 10.0, 200.0, 1.0, _STRENGTH.range_db
    ),
    NumberFlag("onset-delta", "Threshold delta", 0.0, 1.0, 0.01, _PICKING.delta, slider=True),
    _ms("onset-pre-max-ms", "Peak window before (ms)", _PICKING.pre_max_s, 500.0),
    _ms("onset-post-max-ms", "Peak window after (ms)", _PICKING.post_max_s, 500.0),
    _ms("onset-pre-avg-ms", "Mean window before (ms)", _PICKING.pre_avg_s, 1000.0),
    _ms("onset-post-avg-ms", "Mean window after (ms)", _PICKING.post_avg_s, 1000.0),
    _ms("onset-wait-ms", "Wait after an onset (ms)", _PICKING.wait_s, 1000.0),
)


def _number(context: Context, key: str) -> float:
    value = context.number(key)
    assert value is not None  # every option has a default, so the value is never blank
    return value


def configs(context: Context) -> tuple[OnsetStrengthConfig, OnsetPickingConfig]:
    """The flags as the configs of the two stages."""
    lag = context.integer("onset-lag")
    assert lag is not None
    strength = OnsetStrengthConfig(lag=lag, range_db=_number(context, "onset-range-db"))
    picking = OnsetPickingConfig(
        pre_max_s=_number(context, "onset-pre-max-ms") / 1000,
        post_max_s=_number(context, "onset-post-max-ms") / 1000,
        pre_avg_s=_number(context, "onset-pre-avg-ms") / 1000,
        post_avg_s=_number(context, "onset-post-avg-ms") / 1000,
        delta=_number(context, "onset-delta"),
        wait_s=_number(context, "onset-wait-ms") / 1000,
    )
    return strength, picking


def render_onsets(settings: Settings, context: Context) -> tuple[Any, ...]:
    y = clip(settings)
    stft_config = to_stft_config(settings)
    strength_config, picking_config = configs(context)
    detection = detect_onsets(
        y,
        SAMPLE_RATE,
        stft=context.implementation("onset-stft"),
        strength=context.implementation("onset-strength"),
        picking=context.implementation("onset-picking"),
        stft_config=stft_config,
        strength_config=strength_config,
        picking_config=picking_config,
    )
    notes = [n.onset_s for n in plan_notes(to_chord_config(settings))]
    fig = onset_figure(
        y,
        SAMPLE_RATE,
        detection,
        stft_config,
        picking_config,
        strum_onsets=[min(notes)],
        note_onsets=notes,
    )
    if context.time_range is not None:
        fig.update_xaxes(range=list(context.time_range))
    return fig, readout(detection, SAMPLE_RATE, stft_config, notes)


PANELS = (
    Panel(
        id="onsets",
        title="onsets",
        order=250,
        body=lambda: [
            html.H3("Onsets: spectral flux, adaptive threshold and peaks"),
            html.Pre(id=READOUT_ID),
            dcc.Graph(id=ONSETS_GRAPH_ID, config={"displaylogo": False}),
        ],
        outputs=((ONSETS_GRAPH_ID, "figure"), (READOUT_ID, "children")),
        render=render_onsets,
        slots=(
            Slot("onset-stft", "Onsets: STFT", "stft"),
            Slot("onset-strength", "Onsets: strength", "onset_strength"),
            Slot("onset-picking", "Onsets: picking", "onset_picking"),
        ),
        options=OPTIONS,
        graphs_2d=(ONSETS_GRAPH_ID,),
    ),
)
